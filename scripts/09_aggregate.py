#!/usr/bin/env python
# Concatenate the metrics.csv files of several runs into one CSV and print a compact table.
from __future__ import annotations

import argparse
import glob
import logging
from pathlib import Path

import pandas as pd

from privseq.logging_utils import setup_logging

logger = logging.getLogger("09_aggregate")

METRICS_CSV = "metrics.csv"
TABLE_COLUMNS = [
    "domain", "K", "M", "pool_size", "eps_T", "d_m", "W0", "scoring_mode", "mechanism", "seed",
    "reid", "bound_guaranteed", "bound_every_session", "cost_total", "answer_rate", "task_accuracy",
    "text_adv_accuracy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Concatenate the metrics.csv files of several runs into one CSV and print a compact table.", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patterns", nargs="+", help="Glob patterns of run directories or <csv-name> files.")
    parser.add_argument(
        "--csv-name", default=METRICS_CSV,
        help=f"Per-run CSV file name to concatenate (e.g. coverage_summary.csv). Default: {METRICS_CSV}.",
    )
    parser.add_argument(
        "--output", default="outputs/all_metrics.csv", help="Combined CSV to write. Default: outputs/all_metrics.csv."
    )
    parser.add_argument(
        "--all-rows", action="store_true",
        help="Print every row in the table, not only the mean-over-seeds rows (files without a seed column "
        "always show every row).",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING). Default: INFO.")
    return parser.parse_args()


def find_csvs(patterns: list[str], name: str = METRICS_CSV) -> list[Path]:
    found: list[Path] = []
    for pattern in patterns:
        for match in sorted(glob.glob(pattern)):
            path = Path(match)
            if path.is_dir():
                path = path / name
            if path.name == name and path.exists() and path not in found:
                found.append(path)
    return found


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    csvs = find_csvs(args.patterns, args.csv_name)
    if not csvs:
        raise SystemExit(f"No {args.csv_name} found for {args.patterns}")
    frames = []
    for path in csvs:
        frame = pd.read_csv(path, dtype={"seed": str})
        frame.insert(0, "source_dir", str(path.parent))
        frames.append(frame)
        logger.info("%s: %d rows", path, len(frame))
    combined = pd.concat(frames, ignore_index=True, sort=False)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False)
    logger.info("Wrote %s: %d rows from %d runs", out, len(combined), len(csvs))

    shown = combined if (args.all_rows or "seed" not in combined.columns) else combined[combined["seed"] == "mean"]
    if args.csv_name == METRICS_CSV:
        cols = [c for c in TABLE_COLUMNS if c in shown.columns]
    else:
        cols = [c for c in shown.columns if c not in ("source_dir", "run_name", "config_hash")]
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.max_columns", 50):
        print(shown[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
