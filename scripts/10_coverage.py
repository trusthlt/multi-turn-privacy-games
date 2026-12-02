#!/usr/bin/env python
# Candidate coverage of the LP mechanisms.
from __future__ import annotations

import argparse
import csv
import io
import logging
import math
from pathlib import Path

import numpy as np

from privseq.config import add_config_arguments, config_from_args
from privseq.data.items import read_items
from privseq.data.sessions import SessionTable
from privseq.eval.metrics import weighted_mean_and_margin
from privseq.eval.trajectory import discover_mechanisms, importance_weights, prior_weights
from privseq.io import write_text_atomic
from privseq.layout import add_layout_arguments, layout_from_args
from privseq.llm.embed import normalize_rows
from privseq.llm.factory import add_backend_arguments, make_embedder
from privseq.logging_utils import setup_logging
from privseq.mechanisms.sequential import LP_MECHANISMS, load_trajectories, read_floor, trajectory_dir
from privseq.pool.build import load_pool_with_embeddings, read_manifest

logger = logging.getLogger("10_coverage")

# Same config columns as 08_metrics.py, so the CSVs of a sweep line up.
CONFIG_COLUMNS = [
    "run_name", "config_hash", "domain", "scoring_mode", "K", "T", "M", "pool_size", "eps_T", "d_m", "W0",
    "prior_kind",
]
TURN_COLUMNS = [
    "mechanism", "seed", "session_id", "tuple_id", "category_index", "category_name", "turn", "item_id",
    "n_candidates", "best_cos", "mean_cos", "true_category_share", "released_pool_id", "released_kind",
    "released_true_category", "released_cos", "weight",
]
METRICS = ["best_cos", "mean_cos", "true_category_share", "released_cos", "released_true_category"]
ALL_CATEGORIES = "all"
SUMMARY_COLUMNS = (
    CONFIG_COLUMNS + ["mechanism", "category", "n_seeds", "n_sessions", "n_turns"]
    + [c for m in METRICS for c in (m, f"{m}_margin")]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Candidate coverage of the LP mechanisms.", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument("--run-dir", default=None, help="Run directory. Default: Config.output_path().")
    parser.add_argument(
        "--mechanisms", nargs="+", default=None,
        help="LP mechanisms to include (raw and local_only have no candidates and are skipped). "
        "Default: every LP mechanism under <run-dir>/trajectories/ (config order first).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Release seeds. Default: seeds from the config.")
    parser.add_argument(
        "--split", choices=["all", "calibration", "evaluation"], default="evaluation",
        help="Only sessions of this split. Default: evaluation.",
    )
    add_backend_arguments(parser)  # --backend selects the embedder (mock: hash encoder); also --embed-device, --log-level
    return parser.parse_args()


def clean(value):
    """CSV-safe value: NaN and inf become None."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: ("" if clean(row.get(c)) is None else row.get(c)) for c in columns})
    write_text_atomic(path, buf.getvalue())


def lp_mechanisms(requested: list[str] | None, cfg_mechanisms: list[str], found: list[str]) -> list[str]:
    """Requested (or discovered, config order first) mechanisms, restricted to the LP ones."""
    ordered = requested or ([m for m in cfg_mechanisms if m in found] + [m for m in found if m not in cfg_mechanisms])
    skipped = [m for m in ordered if m not in LP_MECHANISMS]
    if skipped:
        logger.info("Skipping non-LP mechanisms %s (no candidate sets)", skipped)
    return [m for m in ordered if m in LP_MECHANISMS]


def turn_coverage(q_vec: np.ndarray, cand_vecs: np.ndarray, cand_true: np.ndarray, released_index: int) -> dict:
    """Coverage numbers of one answered turn (vectors L2-normalised)."""
    cos = cand_vecs @ q_vec
    return {
        "n_candidates": int(cos.size),
        "best_cos": float(cos.max()),
        "mean_cos": float(cos.mean()),
        "true_category_share": float(cand_true.mean()),
        "released_cos": float(cos[released_index]),
        "released_true_category": int(cand_true[released_index]),
    }


def summarize(rows: list[dict], config_cols: dict, mechanism: str, category: str) -> dict:
    """Weighted mean and 95% margin over (seed, session) units of their per-turn means."""
    units: dict[tuple, list[dict]] = {}
    for r in rows:
        units.setdefault((r["seed"], r["session_id"]), []).append(r)
    out = {**config_cols, "mechanism": mechanism, "category": category,
           "n_seeds": len({r["seed"] for r in rows}), "n_sessions": len(units), "n_turns": len(rows)}
    weights = [group[0]["weight"] for group in units.values()]
    for m in METRICS:
        values = [float(np.mean([r[m] for r in group])) for group in units.values()]
        if values:
            out[m], out[f"{m}_margin"] = weighted_mean_and_margin(values, weights)
        else:
            out[m] = out[f"{m}_margin"] = None
    return out


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    layout = layout_from_args(args, cfg)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.output_path()
    seeds = args.seeds or cfg.seeds
    mechanisms = lp_mechanisms(args.mechanisms, cfg.mechanisms, discover_mechanisms(run_dir))
    if not mechanisms:
        raise SystemExit(f"No LP-mechanism trajectories under {run_dir / 'trajectories'}")

    sessions = SessionTable.from_file(layout.sessions)
    items = {it.id: it for it in read_items(layout.labeled_items) if it.id in sessions.all_item_ids()}
    entries, pool_emb = load_pool_with_embeddings(layout.pool_file(None), layout.pool_embeddings)
    pool_emb = normalize_rows(pool_emb)
    row_of = {e.pool_id: i for i, e in enumerate(entries)}
    entry_of = {e.pool_id: e for e in entries}
    manifest_path = layout.pool_manifest(None)
    embedder = make_embedder(args, cfg)
    if manifest_path.exists():
        pool_model = (read_manifest(manifest_path).get("models") or {}).get("embedder")
        if pool_model and pool_model != embedder.model_name:
            logger.warning("Pool was embedded with %s, the configured embedder is %s", pool_model, embedder.model_name)

    prior = prior_weights(cfg)
    weights_by_cat = importance_weights(prior)
    floor = read_floor(run_dir)  # d_m = the floor 05 used (floor.json), else the config d_m
    config_cols = {
        "run_name": cfg.run_name(), "config_hash": cfg.config_hash(), "domain": cfg.domain,
        "scoring_mode": cfg.scoring_mode, "K": cfg.K, "T": cfg.T, "M": cfg.M, "pool_size": cfg.pool_size,
        "eps_T": cfg.eps_total, "d_m": cfg.d_m if floor is None else floor["d_m_used"],
        "W0": float(max(prior)), "prior_kind": cfg.prior.kind,
    }

    # load every selected trajectory first, so all item stems are embedded in one call
    loaded: list[tuple[str, int, object]] = []
    for mech in mechanisms:
        for seed in seeds:
            folder = trajectory_dir(run_dir, mech, seed)
            if not folder.exists():
                logger.warning("No trajectories for %s seed %d; skipped", mech, seed)
                continue
            trajs = [
                tr for tr in load_trajectories(folder)
                if args.split == "all" or sessions.by_id[int(tr.session_id)].split == args.split
            ]
            if not trajs:
                logger.warning("No %s sessions for %s seed %d; skipped", args.split, mech, seed)
            loaded += [(mech, seed, tr) for tr in trajs]
    if not loaded:
        raise SystemExit("No trajectories selected")

    item_ids = sorted({sessions.by_id[int(tr.session_id)].items[rec.t - 1] for _, _, tr in loaded for rec in tr.turns})
    q_emb = embedder.embed([items[i].question for i in item_ids], normalize=True) if item_ids else np.zeros((0, 0))
    if item_ids and q_emb.shape[1] != pool_emb.shape[1]:
        raise SystemExit(
            f"Item embeddings have dimension {q_emb.shape[1]} but the pool embeddings {pool_emb.shape[1]}: "
            "use the embedder (and --backend) the pool was built with"
        )
    q_of = {i: q_emb[k] for k, i in enumerate(item_ids)}

    turn_rows: list[dict] = []
    for mech, seed, tr in loaded:
        session = sessions.by_id[int(tr.session_id)]
        if session.category_index != tr.true_secret:
            raise SystemExit(f"{mech} seed {seed}: trajectory of session {tr.session_id} disagrees with sessions.jsonl")
        for rec in tr.turns:
            ids = [int(c) for c in rec.candidate_ids]
            missing = [c for c in ids if c not in row_of]
            if missing:
                raise SystemExit(f"{mech} seed {seed} session {tr.session_id} turn {rec.t}: pool ids {missing[:5]} "
                                 f"are not in {layout.pool_file(None)}")
            cand_true = np.array([entry_of[c].seed_category == session.category_name for c in ids], dtype=float)
            item_id = session.items[rec.t - 1]
            cov = turn_coverage(q_of[item_id], pool_emb[[row_of[c] for c in ids]], cand_true, int(rec.released_index))
            released_id = int(rec.released_id)
            turn_rows.append({
                "mechanism": mech, "seed": seed, "session_id": int(tr.session_id), "tuple_id": int(tr.tuple_id),
                "category_index": session.category_index, "category_name": session.category_name, "turn": rec.t,
                "item_id": item_id, "released_pool_id": released_id, "released_kind": entry_of[released_id].kind,
                "weight": weights_by_cat[session.category_index], **cov,
            })

    summary_rows: list[dict] = []
    for mech in mechanisms:
        rows = [r for r in turn_rows if r["mechanism"] == mech]
        if not rows:
            continue
        top = summarize(rows, config_cols, mech, ALL_CATEGORIES)
        summary_rows.append(top)
        for name in sessions.category_names:
            cat_rows = [r for r in rows if r["category_name"] == name]
            if cat_rows:
                summary_rows.append(summarize(cat_rows, config_cols, mech, name))
        logger.info("%s: %d turns, best_cos %.4f, released_cos %.4f, true_category_share %.4f", mech, len(rows),
                    top["best_cos"], top["released_cos"], top["true_category_share"])

    write_csv(run_dir / "coverage.csv", TURN_COLUMNS, turn_rows)
    write_csv(run_dir / "coverage_summary.csv", SUMMARY_COLUMNS, summary_rows)
    logger.info("Wrote %s (%d rows) and %s (%d rows)", run_dir / "coverage.csv", len(turn_rows),
                run_dir / "coverage_summary.csv", len(summary_rows))


if __name__ == "__main__":
    main()
