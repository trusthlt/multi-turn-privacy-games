#!/usr/bin/env python
# LP cost at the true secret versus integrator correctness.
from __future__ import annotations

import argparse
import csv
import io
import logging
import math
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

from privseq.config import add_config_arguments, config_from_args
from privseq.data.sessions import SessionTable
from privseq.eval.trajectory import discover_mechanisms, importance_weights, prior_weights
from privseq.io import read_jsonl, write_text_atomic
from privseq.layout import add_layout_arguments, layout_from_args
from privseq.logging_utils import setup_logging
from privseq.mechanisms.sequential import LP_MECHANISMS, load_trajectories, read_floor, trajectory_dir

logger = logging.getLogger("11_cost_vs_accuracy")

CONFIG_COLUMNS = [
    "run_name", "config_hash", "domain", "scoring_mode", "K", "T", "M", "pool_size", "eps_T", "d_m", "W0",
    "prior_kind",
]
POOLED = "lp_pooled"
N_BINS = 5
BINARY = "binary"
EQUAL_WIDTH = f"equal_width_{N_BINS}"
BINARY_TOL = 1e-6
TURN_COLUMNS = [
    "mechanism", "seed", "session_id", "tuple_id", "category_index", "turn", "item_id", "released_pool_id",
    "cost_true", "correct", "cost_bin", "weight",
]
CORR_COLUMNS = [
    f"{level}_{name}" for level in ("turn", "session")
    for name in ("pearson_r", "pearson_p", "spearman_rho", "spearman_p")
]
BIN_COLUMNS = [f"bin_{k}_{f}" for k in range(1, N_BINS + 1) for f in ("lo", "hi", "n", "accuracy")]
SUMMARY_COLUMNS = (
    CONFIG_COLUMNS + ["mechanism", "n_seeds", "n_sessions", "n_turns", "cost_mean", "accuracy", "cost0_share",
                      "binning"]
    + CORR_COLUMNS + BIN_COLUMNS
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LP cost at the true secret versus integrator correctness.", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument("--run-dir", default=None, help="Run directory. Default: Config.output_path().")
    parser.add_argument(
        "--mechanisms", nargs="+", default=None,
        help="LP mechanisms to include (raw and local_only have no LP cost and are skipped). "
        "Default: every LP mechanism under <run-dir>/trajectories/ (config order first).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Release seeds. Default: seeds from the config.")
    parser.add_argument(
        "--split", choices=["all", "calibration", "evaluation"], default="evaluation",
        help="Only sessions of this split. Default: evaluation.",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING). Default: INFO.")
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
    ordered = requested or ([m for m in cfg_mechanisms if m in found] + [m for m in found if m not in cfg_mechanisms])
    skipped = [m for m in ordered if m not in LP_MECHANISMS]
    if skipped:
        logger.info("Skipping non-LP mechanisms %s (no LP cost)", skipped)
    return [m for m in ordered if m in LP_MECHANISMS]


def correlations(x, y) -> dict:
    """Pearson and Spearman (r, p); all NaN when n < 2 or either side is constant."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nan = float("nan")
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"pearson_r": nan, "pearson_p": nan, "spearman_rho": nan, "spearman_p": nan}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # n = 2 and near-constant inputs only warn; the values are kept
        pr = stats.pearsonr(x, y)
        sr = stats.spearmanr(x, y)
    return {"pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
            "spearman_rho": float(sr.statistic), "spearman_p": float(sr.pvalue)}


def is_binary_config(cfg) -> bool:
    return cfg.scoring_mode == "oracle" and float(cfg.cost.sim_weight) == 0.0


def binning_for(costs, binary_config: bool) -> str:
    if not binary_config:
        return EQUAL_WIDTH
    c = np.asarray(costs, dtype=np.float64)
    if np.all((np.abs(c) <= BINARY_TOL) | (np.abs(c - 1.0) <= BINARY_TOL)):
        return BINARY
    logger.warning("Q should be binary (oracle, sim_weight 0) but some costs are not 0 or 1; using %d bins", N_BINS)
    return EQUAL_WIDTH


def cost_bin(cost: float, binning: str) -> int:
    """1-based bin: binary 1 (cost 0) / 2 (cost 1); equal width 1..N_BINS on [0, 1], last bin closed."""
    if binning == BINARY:
        return 1 if cost < 0.5 else 2
    return int(min(max(math.floor(cost * N_BINS), 0), N_BINS - 1)) + 1


def bin_edges(binning: str) -> list[tuple[float, float]]:
    if binning == BINARY:
        return [(0.0, 0.0), (1.0, 1.0)]
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    return [(float(edges[k]), float(edges[k + 1])) for k in range(N_BINS)]


def weighted(values, weights) -> float:
    w = np.asarray(weights, dtype=np.float64)
    return float(np.dot(w, np.asarray(values, dtype=np.float64)) / w.sum()) if w.sum() > 0 else float("nan")


def cost0_share(costs, weights, binning: str) -> float | None:
    """Weighted share of turns with cost 0 (|cost| <= BINARY_TOL); None unless the binning is binary."""
    if binning != BINARY:
        return None
    zero = [1.0 if abs(float(c)) <= BINARY_TOL else 0.0 for c in costs]
    return weighted(zero, weights)


def summarize(rows: list[dict], binning: str, config_cols: dict, mechanism: str) -> dict:
    """Correlations, weighted means and bin accuracies of a set of turn rows."""
    costs = [r["cost_true"] for r in rows]
    correct = [r["correct"] for r in rows]
    weights = [r["weight"] for r in rows]
    sessions: dict[tuple, list[dict]] = {}
    for r in rows:
        sessions.setdefault((r["mechanism"], r["seed"], r["session_id"]), []).append(r)
    out = {**config_cols, "mechanism": mechanism, "n_seeds": len({r["seed"] for r in rows}),
           "n_sessions": len(sessions), "n_turns": len(rows), "cost_mean": weighted(costs, weights),
           "accuracy": weighted(correct, weights), "cost0_share": cost0_share(costs, weights, binning),
           "binning": binning}
    out.update({f"turn_{k}": v for k, v in correlations(costs, correct).items()})
    summed = [sum(r["cost_true"] for r in group) for group in sessions.values()]
    acc = [sum(r["correct"] for r in group) / len(group) for group in sessions.values()]
    out.update({f"session_{k}": v for k, v in correlations(summed, acc).items()})
    for k, (lo, hi) in enumerate(bin_edges(binning), start=1):
        in_bin = [r for r in rows if r["cost_bin"] == k]
        out[f"bin_{k}_lo"], out[f"bin_{k}_hi"], out[f"bin_{k}_n"] = lo, hi, len(in_bin)
        out[f"bin_{k}_accuracy"] = (
            weighted([r["correct"] for r in in_bin], [r["weight"] for r in in_bin]) if in_bin else None
        )
    return out


def join_turns(trajs, records: list[dict], mech: str, seed: int, weights_by_cat: list[float]) -> list[dict]:
    """Turn rows (without cost_bin) of one mechanism and seed; raises SystemExit on any mismatch."""
    by_session = {int(r["session_id"]): r for r in records}
    rows = []
    for tr in trajs:
        sid = int(tr.session_id)
        rec = by_session.get(sid)
        if rec is None:
            raise SystemExit(f"{mech} seed {seed}: no integrator record for session {sid} (rerun 06_integrate.py)")
        turns = {int(t["turn"]): t for t in rec["turns"]}
        answered = [r.t for r in tr.turns]
        if sorted(turns) != answered:
            raise SystemExit(f"{mech} seed {seed} session {sid}: integrator turns {sorted(turns)} != answered "
                             f"turns {answered} (stale 06 output; rerun 06_integrate.py)")
        for turn in tr.turns:
            integ = turns[turn.t]
            if integ.get("pool_id") is not None and int(integ["pool_id"]) != int(turn.released_id):
                raise SystemExit(f"{mech} seed {seed} session {sid} turn {turn.t}: integrator pool id "
                                 f"{integ['pool_id']} != released {turn.released_id} (rerun 06_integrate.py)")
            if turn.cost_true is None:
                raise SystemExit(f"{mech} seed {seed} session {sid} turn {turn.t}: no cost_true in the trajectory")
            rows.append({
                "mechanism": mech, "seed": seed, "session_id": sid, "tuple_id": int(tr.tuple_id),
                "category_index": int(tr.true_secret), "turn": turn.t, "item_id": integ.get("item_id"),
                "released_pool_id": int(turn.released_id), "cost_true": float(turn.cost_true),
                "correct": int(bool(integ["correct"])), "weight": weights_by_cat[int(tr.true_secret)],
            })
    return rows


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
    prior = prior_weights(cfg)
    weights_by_cat = importance_weights(prior)
    floor = read_floor(run_dir)  # d_m = the floor 05 used (floor.json), else the config d_m
    config_cols = {
        "run_name": cfg.run_name(), "config_hash": cfg.config_hash(), "domain": cfg.domain,
        "scoring_mode": cfg.scoring_mode, "K": cfg.K, "T": cfg.T, "M": cfg.M, "pool_size": cfg.pool_size,
        "eps_T": cfg.eps_total, "d_m": cfg.d_m if floor is None else floor["d_m_used"],
        "W0": float(max(prior)), "prior_kind": cfg.prior.kind,
    }

    turn_rows: list[dict] = []
    for mech in mechanisms:
        for seed in seeds:
            folder = trajectory_dir(run_dir, mech, seed)
            results = run_dir / "integrator" / mech / f"seed_{seed}" / "results.jsonl"
            if not folder.exists():
                logger.warning("No trajectories for %s seed %d; skipped", mech, seed)
                continue
            if not results.exists():
                logger.warning("No integrator results for %s seed %d (run 06_integrate.py); skipped", mech, seed)
                continue
            trajs = [
                tr for tr in load_trajectories(folder)
                if args.split == "all" or sessions.by_id[int(tr.session_id)].split == args.split
            ]
            turn_rows += join_turns(trajs, read_jsonl(results), mech, seed, weights_by_cat)
    if not turn_rows:
        raise SystemExit("No answered turns with integrator results")

    binning = binning_for([r["cost_true"] for r in turn_rows], is_binary_config(cfg))
    for r in turn_rows:
        r["cost_bin"] = cost_bin(r["cost_true"], binning)

    summary_rows = []
    for mech in mechanisms:
        rows = [r for r in turn_rows if r["mechanism"] == mech]
        if rows:
            summary_rows.append(summarize(rows, binning, config_cols, mech))
    summary_rows.append(summarize(turn_rows, binning, config_cols, POOLED))
    for s in summary_rows:
        logger.info("%s: %d turns, accuracy %.4f, cost %.4f, turn pearson %s, session pearson %s", s["mechanism"],
                    s["n_turns"], s["accuracy"], s["cost_mean"], clean(s["turn_pearson_r"]),
                    clean(s["session_pearson_r"]))

    write_csv(run_dir / "cost_vs_accuracy.csv", TURN_COLUMNS, turn_rows)
    write_csv(run_dir / "cost_vs_accuracy_summary.csv", SUMMARY_COLUMNS, summary_rows)
    logger.info("Wrote %s (%d rows) and %s (%d rows, binning %s)", run_dir / "cost_vs_accuracy.csv", len(turn_rows),
                run_dir / "cost_vs_accuracy_summary.csv", len(summary_rows), binning)


if __name__ == "__main__":
    main()
