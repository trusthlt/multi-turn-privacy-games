#!/usr/bin/env python
# Paired difference of two mechanisms on the same sessions, with its 95% CI.
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
from pathlib import Path

import numpy as np

from privseq.config import add_config_arguments, config_from_args
from privseq.data.sessions import SessionTable
from privseq.eval.metrics import CONFIG_COLUMNS, config_columns, session_metrics, weighted_mean_and_margin
from privseq.eval.trajectory import importance_weights, prior_weights
from privseq.io import read_jsonl, write_text_atomic
from privseq.layout import add_layout_arguments, layout_from_args
from privseq.logging_utils import setup_logging
from privseq.mechanisms.sequential import load_trajectories, trajectory_dir

logger = logging.getLogger("12_paired_diff")

OUTPUT_CSV = "paired_diff.csv"
RESULT_COLUMNS = ["a", "b", "field", "seed", "n_seeds", "n_pairs", "mean_diff", "margin", "ci_low", "ci_high",
                  "ci_excludes_zero"]
CSV_COLUMNS = CONFIG_COLUMNS + RESULT_COLUMNS
# Field computed from the integrator results (06) instead of the trajectories.
TASK_FIELD = "task_accuracy"
DEFAULT_PAIRS = ["ours:dp_only", "ours:eps0_generic", "ours:local_only"]
DEFAULT_FIELDS = ["reid_expected", "e_dist", TASK_FIELD]
# Seed label of the row over all seeds (as in 08_metrics.py).
MEAN_SEED = "mean"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired difference of two mechanisms on the same sessions, with its 95% CI.", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument("--run-dir", default=None, help="Run directory. Default: Config.output_path().")
    parser.add_argument(
        "--pairs", nargs="+", default=DEFAULT_PAIRS, metavar="A:B",
        help="Mechanism pairs a:b; the difference is a - b. Default: " + " ".join(DEFAULT_PAIRS) + ".",
    )
    parser.add_argument(
        "--fields", nargs="+", default=DEFAULT_FIELDS,
        help="Fields to compare: per-session fields of privseq.eval.metrics.session_metrics (from the "
        f"trajectories), and {TASK_FIELD} (pooled task accuracy from the integrator results of 06_integrate.py). "
        "Default: " + " ".join(DEFAULT_FIELDS) + ".",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Release seeds. Default: seeds from the config.")
    parser.add_argument(
        "--split", choices=["all", "calibration", "evaluation"], default="evaluation",
        help="Only sessions of this split. Default: evaluation.",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING). Default: INFO.")
    return parser.parse_args()


def parse_pair(text: str) -> tuple[str, str]:
    parts = text.split(":")
    if len(parts) != 2 or not all(parts) or parts[0] == parts[1]:
        raise SystemExit(f"--pairs entries look like a:b with two different mechanisms, got {text!r}")
    return parts[0], parts[1]


def paired_difference(rows_a: list[dict], rows_b: list[dict], field: str) -> dict | None:
    """Weighted mean of a_i - b_i over sessions paired by session_id, its 95% margin and CI.

    rows_*: per-session dicts of session_metrics (with 'session_id' and 'weight').
    Raises ValueError when the two session sets differ; returns None when a session
    has no value for `field`.
    """
    a = {str(r["session_id"]): r for r in rows_a}
    b = {str(r["session_id"]): r for r in rows_b}
    if set(a) != set(b):
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        raise ValueError(f"session sets differ: {len(only_a)} only in a (e.g. {only_a[:3]}), "
                         f"{len(only_b)} only in b (e.g. {only_b[:3]})")
    if not a:
        raise ValueError("no sessions")
    ids = sorted(a)
    if any(a[i].get(field) is None or b[i].get(field) is None for i in ids):
        return None
    diffs = [float(a[i][field]) - float(b[i][field]) for i in ids]
    weights = [float(a[i]["weight"]) for i in ids]
    mean, margin = weighted_mean_and_margin(diffs, weights)
    low, high = mean - margin, mean + margin
    return {"n_pairs": len(ids), "mean_diff": mean, "margin": margin, "ci_low": low, "ci_high": high,
            "ci_excludes_zero": bool(low > 0.0 or high < 0.0)}


def paired_ratio_difference(rows_a: list[dict], rows_b: list[dict]) -> dict | None:
    """Paired difference of pooled task accuracy p_a - p_b, its 95% margin and CI.

    rows_*: per-session dicts with 'session_id', 'weight' (w_i, the same for a and b;
    the weights of a are used), 'n_correct' (c_i) and 'n_answered' (n_i).

    p = sum_i w_i c_i / sum_i w_i n_i, as summarize_task of privseq.eval.integrator
    (pooled over answered turns, not a mean of per-session accuracies). The margin
    treats the session as the unit and linearizes the two ratios: with
    m = sum_i w_i n_i / sum_i w_i,
        z_i = (c_a,i - p_a n_a,i) / m_a - (c_b,i - p_b n_b,i) / m_b,
    whose weighted mean is 0, the margin is the one of weighted_mean_and_margin(z, w)
    and CI = [p_a - p_b - margin, p_a - p_b + margin]. With n_a,i = n_b,i = n for every
    session and w_i = 1 this is the paired interval of the per-session accuracies.

    Raises ValueError when the two session sets differ; returns None when a or b has
    no answered turn (sum_i w_i n_i = 0).
    """
    a = {str(r["session_id"]): r for r in rows_a}
    b = {str(r["session_id"]): r for r in rows_b}
    if set(a) != set(b):
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        raise ValueError(f"session sets differ: {len(only_a)} only in a (e.g. {only_a[:3]}), "
                         f"{len(only_b)} only in b (e.g. {only_b[:3]})")
    if not a:
        raise ValueError("no sessions")
    ids = sorted(a)
    w = np.array([float(a[i]["weight"]) for i in ids])
    c_a = np.array([float(a[i]["n_correct"]) for i in ids])
    n_a = np.array([float(a[i]["n_answered"]) for i in ids])
    c_b = np.array([float(b[i]["n_correct"]) for i in ids])
    n_b = np.array([float(b[i]["n_answered"]) for i in ids])
    answered_a, answered_b = float(np.dot(w, n_a)), float(np.dot(w, n_b))
    if answered_a <= 0.0 or answered_b <= 0.0:
        return None
    p_a, p_b = float(np.dot(w, c_a)) / answered_a, float(np.dot(w, c_b)) / answered_b
    m_a, m_b = answered_a / float(w.sum()), answered_b / float(w.sum())
    z = (c_a - p_a * n_a) / m_a - (c_b - p_b * n_b) / m_b
    _, margin = weighted_mean_and_margin(z.tolist(), w.tolist())
    diff = p_a - p_b
    low, high = diff - margin, diff + margin
    return {"n_pairs": len(ids), "mean_diff": diff, "margin": margin, "ci_low": low, "ci_high": high,
            "ci_excludes_zero": bool(low > 0.0 or high < 0.0)}


def check_same_sessions(per_seed_rows: list[list[dict]]) -> list[str]:
    """Sorted session ids shared by every seed; ValueError when the sets differ between seeds."""
    if not per_seed_rows:
        raise ValueError("no seeds")
    sets = [{str(r["session_id"]) for r in rows} for rows in per_seed_rows]
    if any(ids != sets[0] for ids in sets[1:]):
        sizes = ", ".join(str(len(ids)) for ids in sets)
        raise ValueError(f"session sets differ between seeds (sizes {sizes})")
    return sorted(sets[0])


def seed_mean_rows(per_seed_rows: list[list[dict]], field: str) -> list[dict]:
    """Per-session mean over seeds of `field`, for one mechanism.

    per_seed_rows: one list of per-session dicts (session_metrics) per seed. The weight
    is the one of the first seed (the session weight is the same in every seed). The
    value is None when some seed has no value for the session. Raises ValueError when
    the session sets differ between seeds.
    """
    ids = check_same_sessions(per_seed_rows)
    by_seed = [{str(r["session_id"]): r for r in rows} for rows in per_seed_rows]
    out = []
    for i in ids:
        values = [rows[i].get(field) for rows in by_seed]
        mean = None if any(v is None for v in values) else float(np.mean([float(v) for v in values]))
        out.append({"session_id": i, "weight": float(by_seed[0][i]["weight"]), field: mean})
    return out


def seed_summed_task_rows(per_seed_rows: list[list[dict]]) -> list[dict]:
    """Per-session n_correct and n_answered summed over seeds, for one mechanism.

    per_seed_rows: one list of task rows (session_id, weight, n_correct, n_answered) per
    seed. The weight is the one of the first seed. Raises ValueError when the session
    sets differ between seeds.
    """
    ids = check_same_sessions(per_seed_rows)
    by_seed = [{str(r["session_id"]): r for r in rows} for rows in per_seed_rows]
    return [{"session_id": i, "weight": float(by_seed[0][i]["weight"]),
             "n_correct": sum(float(rows[i]["n_correct"]) for rows in by_seed),
             "n_answered": sum(float(rows[i]["n_answered"]) for rows in by_seed)} for i in ids]


def across_seed_difference(per_seed_a: list[list[dict]], per_seed_b: list[list[dict]], field: str) -> dict | None:
    """Paired difference a - b of `field` over all seeds together (the seed = "mean" row).

    per_seed_*: one list of per-session rows per seed, in the same seed order for a and
    b. task_accuracy: paired_ratio_difference on the counts summed over seeds; other
    fields: paired_difference on the per-session means over seeds. Raises ValueError
    when the session sets differ (between seeds or between a and b); returns None as
    the two functions do.
    """
    if len(per_seed_a) != len(per_seed_b):
        raise ValueError("a and b have a different number of seeds")
    if field == TASK_FIELD:
        return paired_ratio_difference(seed_summed_task_rows(per_seed_a), seed_summed_task_rows(per_seed_b))
    return paired_difference(seed_mean_rows(per_seed_a, field), seed_mean_rows(per_seed_b, field), field)


def integrator_results_path(run_dir: Path, mechanism: str, seed: int) -> Path:
    """`<run_dir>/integrator/<mechanism>/seed_<seed>/results.jsonl` (written by 06_integrate.py)."""
    return run_dir / "integrator" / mechanism / f"seed_{seed}" / "results.jsonl"


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    layout = layout_from_args(args, cfg)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.output_path()
    seeds = args.seeds or cfg.seeds
    pairs = [parse_pair(p) for p in args.pairs]
    traj_fields = [f for f in args.fields if f != TASK_FIELD]
    dist = None
    if traj_fields:  # distance.json is only needed for the trajectory fields
        distance_path = run_dir / "distance.json"
        if not distance_path.exists():
            raise SystemExit(f"{distance_path} is missing (written by 05_run_mechanisms.py)")
        with open(distance_path, "r", encoding="utf-8") as fh:
            dist = np.asarray(json.load(fh)["matrix"], dtype=np.float64)
    sessions = SessionTable.from_file(layout.sessions)
    config_cols = config_columns(cfg, run_dir, prior_weights(cfg))
    # Category weights of 06_integrate.py (None = all 1 under the uniform prior).
    task_weights = None if cfg.prior.kind == "uniform" else importance_weights(prior_weights(cfg))

    def in_split(session_id) -> bool:
        return args.split == "all" or sessions.by_id[int(session_id)].split == args.split

    def session_rows(mech: str, seed: int) -> list[dict] | None:
        folder = trajectory_dir(run_dir, mech, seed)
        if not folder.exists():
            return None
        trajs = [tr for tr in load_trajectories(folder) if in_split(tr.session_id)]
        return [session_metrics(tr, dist) for tr in trajs] or None

    def task_rows(mech: str, seed: int) -> list[dict] | None:
        path = integrator_results_path(run_dir, mech, seed)
        if not path.exists():
            return None
        return [{"session_id": rec["session_id"], "n_correct": rec["n_correct"], "n_answered": rec["n_answered"],
                 "weight": 1.0 if task_weights is None else float(task_weights[rec["category_index"]])}
                for rec in read_jsonl(path) if in_split(rec["session_id"])]

    rows: list[dict] = []
    for a, b in pairs:
        # field -> [(seed, rows of a, rows of b)] of the seeds that gave a per-seed row
        used: dict[str, list[tuple[int, list[dict], list[dict]]]] = {}
        for seed in seeds:
            traj_a = traj_b = task_a = task_b = None
            traj_ok = task_ok = False
            if traj_fields:
                traj_a, traj_b = session_rows(a, seed), session_rows(b, seed)
                missing = [m for m, r in ((a, traj_a), (b, traj_b)) if r is None]
                traj_ok = not missing
                if missing:
                    logger.warning("%s:%s seed %d skipped for %s: no %s trajectories for %s",
                                   a, b, seed, " ".join(traj_fields), args.split, missing)
            if TASK_FIELD in args.fields:
                task_a, task_b = task_rows(a, seed), task_rows(b, seed)
                missing = [str(integrator_results_path(run_dir, m, seed))
                           for m, r in ((a, task_a), (b, task_b)) if r is None]
                empty = [m for m, r in ((a, task_a), (b, task_b)) if r is not None and not r]
                task_ok = not missing and not empty
                if missing:
                    logger.warning("%s:%s seed %d skipped for %s: %s missing (run 06_integrate.py)",
                                   a, b, seed, TASK_FIELD, ", ".join(missing))
                elif empty:
                    logger.warning("%s:%s seed %d skipped for %s: no %s sessions in the integrator results of %s",
                                   a, b, seed, TASK_FIELD, args.split, empty)
            for field in args.fields:
                if not (task_ok if field == TASK_FIELD else traj_ok):
                    continue  # input missing; warned above
                try:
                    if field == TASK_FIELD:
                        res = paired_ratio_difference(task_a, task_b)
                    else:
                        res = paired_difference(traj_a, traj_b, field)
                except ValueError as exc:
                    raise SystemExit(f"{a}:{b} seed {seed}: {exc}") from exc
                if res is None:
                    if field == TASK_FIELD:
                        logger.warning("%s:%s seed %d: a mechanism has no answered turn in the %s split; %s skipped",
                                       a, b, seed, args.split, field)
                    else:
                        logger.warning("%s:%s seed %d: some session has no %s; skipped", a, b, seed, field)
                    continue
                rows.append({**config_cols, "a": a, "b": b, "field": field, "seed": seed, "n_seeds": 1, **res})
                used.setdefault(field, []).append(
                    (seed, task_a, task_b) if field == TASK_FIELD else (seed, traj_a, traj_b))
        for field in args.fields:  # the "mean" rows of this pair, after its per-seed rows
            entries = used.get(field, [])
            if len(entries) < 2:
                continue  # one seed (or none): no row over seeds
            used_seeds = [seed for seed, _, _ in entries]
            try:
                res = across_seed_difference([ra for _, ra, _ in entries], [rb for _, _, rb in entries], field)
            except ValueError as exc:
                logger.warning("%s:%s %s: no %s row over seeds %s: %s", a, b, field, MEAN_SEED, used_seeds, exc)
                continue
            if res is None:
                logger.warning("%s:%s %s: no %s row over seeds %s (no answered turn or a missing value)",
                               a, b, field, MEAN_SEED, used_seeds)
                continue
            logger.info("%s:%s %s: %s row over seeds %s", a, b, field, MEAN_SEED, used_seeds)
            rows.append({**config_cols, "a": a, "b": b, "field": field, "seed": MEAN_SEED,
                         "n_seeds": len(entries), **res})

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in CSV_COLUMNS})
    write_text_atomic(run_dir / OUTPUT_CSV, buf.getvalue())
    lines = [f"{'pair':<24} {'field':<16} {'seed':>4} {'n':>5} {'mean diff':>10} {'95% CI':>22}  excl. 0"]
    for r in rows:
        ci = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        lines.append(f"{r['a'] + ':' + r['b']:<24} {r['field']:<16} {r['seed']:>4} {r['n_pairs']:>5} "
                     f"{r['mean_diff']:>+10.4f} {ci:>22}  {r['ci_excludes_zero']}")
    logger.info("Paired differences (a - b):\n%s", "\n".join(lines))
    logger.info("Wrote %s (%d rows)", run_dir / OUTPUT_CSV, len(rows))


if __name__ == "__main__":
    main()
