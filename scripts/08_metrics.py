#!/usr/bin/env python
# Collect all metrics of a run into metrics.json and metrics.csv.
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
from pathlib import Path

import numpy as np

from privseq.config import add_config_arguments, config_from_args
from privseq.data.sessions import SessionTable
from privseq.eval.metrics import CONFIG_COLUMNS, aggregate_metrics, config_columns
from privseq.eval.text_adversary import text_tiers, tier_attack_dir, tier_column
from privseq.eval.trajectory import discover_mechanisms, prior_weights
from privseq.io import write_text_atomic
from privseq.layout import add_layout_arguments, layout_from_args
from privseq.logging_utils import setup_logging
from privseq.lp.perturn import distortion_risk
from privseq.mechanisms.sequential import load_trajectories, trajectory_dir

logger = logging.getLogger("08_metrics")

# Columns that need the formal adversary (empty for non-formal mechanisms, except passthrough_formal).
FORMAL_COLUMNS = [
    "reid", "reid_margin", "reid_hit", "reid_hit_margin", "bayes_error", "e_dist", "e_dist_margin",
    "bound_unstopped", "bound_guaranteed", "bound_session", "bound_every_session", "bayes_error_min", "dp_term",
    "eps_used", "eps_max", "cost_total", "cost_total_margin",
    "cost_per_answered_turn", "floor_violations", "solve_time_mean", "solve_time_p95", "latency_mean",
    "latency_p95", "eps_schedule", "d_m_schedule",
]
OTHER_COLUMNS = [
    "answer_rate", "answer_rate_margin", "stop_rate", "n_stopped", "task_accuracy", "text_adv_accuracy",
    "text_adv_unparsed", "nli_accuracy",
]
# Columns that get a <column>_std in the mean row.
STD_COLUMNS = [
    "reid", "reid_hit", "bayes_error", "e_dist", "bound_guaranteed", "cost_total", "cost_per_answered_turn",
    "answer_rate", "stop_rate", "task_accuracy", "text_adv_accuracy", "nli_accuracy", "solve_time_mean",
    "latency_mean",
]
NON_NUMERIC = {"eps_schedule", "d_m_schedule"}
# Worst-case quantities: the mean row holds their minimum over seeds, not the mean.
MIN_OVER_SEEDS = {"bound_unstopped", "bound_guaranteed", "bound_session", "bound_every_session", "bayes_error_min"}
CSV_COLUMNS = (
    CONFIG_COLUMNS + ["mechanism", "seed", "n_seeds", "n_sessions"] + FORMAL_COLUMNS + OTHER_COLUMNS
    + [f"{c}_std" for c in STD_COLUMNS]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect all metrics of a run into metrics.json and metrics.csv.", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument("--run-dir", default=None, help="Run directory. Default: Config.output_path().")
    parser.add_argument(
        "--mechanisms", nargs="+", default=None,
        help="Mechanisms to include. Default: every directory under <run-dir>/trajectories/ (config order first).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Release seeds. Default: seeds from the config.")
    parser.add_argument(
        "--split", choices=["all", "calibration", "evaluation"], default="evaluation",
        help="Only sessions of this split. Default: evaluation.",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING). Default: INFO.")
    return parser.parse_args()


def clean(value):
    """JSON/CSV-safe value: NaN and inf become None, recursively in lists and dicts."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def schedule(values) -> str | None:
    if values is None:
        return None
    return ";".join("inf" if v is None else f"{v:g}" for v in values)


def passthrough_formal(mechanism: str, prior, dist) -> dict:
    """Formal columns that are known exactly for a passthrough mechanism (see the module docstring).

    local_only: nothing is released, the posterior is the prior. raw: cost 0 by convention
    (the user's own question, oracle cost at the true secret is 0). Others: nothing.
    """
    if mechanism == "local_only":
        W0 = float(max(prior))
        return {
            "reid": W0, "reid_margin": 0.0, "bayes_error": 1.0 - W0,
            "e_dist": distortion_risk(np.asarray(prior, dtype=np.float64), dist), "e_dist_margin": 0.0,
            "bound_unstopped": 1.0 - W0, "bound_guaranteed": 1.0 - W0, "bound_session": 1.0 - W0,
            "bound_every_session": 1.0 - W0, "dp_term": 1.0 - W0, "bayes_error_min": 1.0 - W0,
        }
    if mechanism == "raw":
        return {"cost_total": 0.0, "cost_per_answered_turn": 0.0}
    return {}


def metric_row(agg: dict, integ: dict | None, text: dict | None, nli: dict | None = None,
               tiers: dict | None = None, prior=None, dist=None) -> dict:
    """One CSV row. `tiers`: tier column -> that tier's text-adversary summary (or None).

    Non-formal mechanisms get empty formal columns, except the exact values of
    passthrough_formal (needs `prior` and `dist`).
    """
    formal = bool(agg["formal"])
    row = {
        "reid": agg["reid_expected"], "reid_margin": agg["reid_expected_margin"],
        "reid_hit": agg["reid_hit"], "reid_hit_margin": agg["reid_hit_margin"],
        "bayes_error": agg["bayes_error"], "e_dist": agg["e_dist"], "e_dist_margin": agg["e_dist_margin"],
        "bound_unstopped": agg["bound_unstopped"], "bound_guaranteed": agg["bound_guaranteed"],
        "bound_session": agg["bound_session"], "bound_every_session": agg["bound_every_session"],
        "bayes_error_min": agg["bayes_error_min"], "dp_term": agg["dp_term"], "eps_used": agg["eps_used"],
        "eps_max": agg["eps_max"], "cost_total": agg["cost_total"], "cost_total_margin": agg["cost_total_margin"],
        "cost_per_answered_turn": agg["cost_per_answered_turn"], "floor_violations": agg["floor_violations"],
        "solve_time_mean": agg["solve_time_mean"], "solve_time_p95": agg["solve_time_p95"],
        "latency_mean": agg["latency_mean"], "latency_p95": agg["latency_p95"],
        "eps_schedule": schedule(agg["eps"]), "d_m_schedule": schedule(agg["d_m"]),
        "answer_rate": agg["answer_rate"], "answer_rate_margin": agg["answer_rate_margin"],
        "stop_rate": agg["stop_rate"], "n_stopped": agg["n_stopped"],
        "task_accuracy": None if integ is None else integ.get("task_accuracy"),
        "text_adv_accuracy": None if text is None else text.get("accuracy"),
        "text_adv_unparsed": None if text is None else text.get("n_unparsed"),
        "nli_accuracy": None if nli is None else nli.get("accuracy"),
    }
    for col, summary in (tiers or {}).items():
        row[col] = None if summary is None else summary.get("accuracy")
    if not formal:
        row.update({c: None for c in FORMAL_COLUMNS})
        if prior is not None and dist is not None:
            row.update(passthrough_formal(agg["mechanism"], prior, dist))
    return {k: clean(v) for k, v in row.items()}


def mean_row(rows: list[dict], extra_columns: list[str] | None = None) -> dict:
    """Mean over seeds of every numeric metric column, plus <column>_std for STD_COLUMNS and extra_columns.

    MIN_OVER_SEEDS columns (worst-case bounds) take the minimum over seeds instead of the mean;
    their _std (bound_guaranteed_std) is still the standard deviation over seeds.
    """
    out: dict = {}
    extra = list(extra_columns or [])
    for col in FORMAL_COLUMNS + OTHER_COLUMNS + extra:
        if col in NON_NUMERIC:
            values = {r[col] for r in rows}
            out[col] = values.pop() if len(values) == 1 else None
            continue
        values = [r[col] for r in rows if r[col] is not None]
        if col in MIN_OVER_SEEDS:
            out[col] = float(np.min(values)) if values else None
        else:
            out[col] = float(np.mean(values)) if values else None
        if col in STD_COLUMNS or col in extra:
            out[f"{col}_std"] = (float(np.std(values, ddof=1)) if len(values) > 1 else 0.0) if values else None
    return out


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    layout = layout_from_args(args, cfg)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.output_path()
    seeds = args.seeds or cfg.seeds
    found = discover_mechanisms(run_dir)
    mechanisms = args.mechanisms or ([m for m in cfg.mechanisms if m in found] + [m for m in found if m not in cfg.mechanisms])
    if not mechanisms:
        raise SystemExit(f"No trajectories under {run_dir / 'trajectories'}")
    distance = read_json(run_dir / "distance.json")
    if distance is None:
        raise SystemExit(f"{run_dir / 'distance.json'} is missing (written by 05_run_mechanisms.py)")
    dist = np.asarray(distance["matrix"], dtype=np.float64)
    sessions = SessionTable.from_file(layout.sessions)

    prior = prior_weights(cfg)
    config_cols = config_columns(cfg, run_dir, prior)

    tiers = text_tiers(cfg.models)
    tier_cols = [tier_column(short) for short, _ in tiers]
    tier_dirs = {tier_column(short): tier_attack_dir(run_dir, short, len(tiers)) for short, _ in tiers}
    first_tier_dir = tier_dirs[tier_cols[0]]
    columns = CSV_COLUMNS + tier_cols + [f"{c}_std" for c in tier_cols]

    rows: list[dict] = []
    details: dict = {}
    for mech in mechanisms:
        seed_rows = []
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
                continue
            agg, _ = aggregate_metrics(trajs, dist)
            integ = read_json(run_dir / "integrator" / mech / f"seed_{seed}" / "summary.json")
            text = read_json(first_tier_dir / mech / f"seed_{seed}" / "summary.json")
            nli = read_json(run_dir / "attacks" / "nli" / mech / f"seed_{seed}" / "summary.json")
            tier_summaries = {c: read_json(d / mech / f"seed_{seed}" / "summary.json") for c, d in tier_dirs.items()}
            if integ is None:
                logger.warning("No integrator summary for %s seed %d (run 06_integrate.py)", mech, seed)
            if text is None:
                logger.warning("No text-adversary summary for %s seed %d (run 07_attack.py)", mech, seed)
            for col, summary in tier_summaries.items():
                if summary is None and len(tier_summaries) > 1:
                    logger.warning("No %s summary for %s seed %d (tier not run, e.g. 07 --tiers); column left empty",
                                   col, mech, seed)
            row = {**config_cols, "mechanism": mech, "seed": seed, "n_seeds": 1, "n_sessions": agg["n_sessions"],
                   **metric_row(agg, integ, text, nli, tier_summaries, prior=prior, dist=dist)}
            seed_rows.append(row)
            details.setdefault(mech, {})[f"seed_{seed}"] = clean(
                {"formal": agg, "integrator": integ, "text_adversary": text, "nli_adversary": nli,
                 "text_tiers": tier_summaries})
            logger.info("%s seed %d: reid %s, task accuracy %s, text adversary %s", mech, seed,
                        row["reid"], row["task_accuracy"], row["text_adv_accuracy"])
        if not seed_rows:
            continue
        rows.extend(seed_rows)
        rows.append({**config_cols, "mechanism": mech, "seed": "mean", "n_seeds": len(seed_rows),
                     "n_sessions": seed_rows[0]["n_sessions"], **mean_row(seed_rows, tier_cols)})

    write_text_atomic(run_dir / "metrics.json", json.dumps(
        {"config": config_cols, "split": args.split, "rows": rows, "details": details}, indent=1, allow_nan=False))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in columns})
    write_text_atomic(run_dir / "metrics.csv", buf.getvalue())
    logger.info("Wrote %s and %s (%d rows)", run_dir / "metrics.json", run_dir / "metrics.csv", len(rows))


if __name__ == "__main__":
    main()
