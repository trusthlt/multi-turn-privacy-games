#!/usr/bin/env python
# Build the paired sessions (Appendix C.1).
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from privseq.config import add_config_arguments, config_from_args
from privseq.data.items import read_items
from privseq.data.sessions import (
    InsufficientItemsError,
    build_sessions,
    group_by_category,
    scheme_categories,
    write_sessions,
)
from privseq.io import write_text_atomic
from privseq.layout import add_layout_arguments, layout_from_args, scheme_path_from_args
from privseq.logging_utils import setup_logging
from privseq.pool.build import file_sha256

logger = logging.getLogger("01d_sessions")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the paired sessions (Appendix C.1).", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument(
        "--input", default=None, help="Prefiltered items JSONL. Default: <work-dir>/prefilter/items.jsonl."
    )
    parser.add_argument(
        "--sessions-per-category", type=int, default=None,
        help="Sessions (= tuples) per category. Default: sessions.per_category from the config (60).",
    )
    parser.add_argument(
        "--calibration-tuples", type=int, default=None,
        help="Number of calibration tuples. Default: sessions.calibration_tuples from the config (12).",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING). Default: INFO.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    layout = layout_from_args(args, cfg)
    scfg = cfg.sessions
    n = args.sessions_per_category or scfg.per_category
    n_cal = scfg.calibration_tuples if args.calibration_tuples is None else args.calibration_tuples
    input_path = Path(args.input) if args.input else layout.prefilter_items

    categories = scheme_categories(scheme_path_from_args(args, cfg), scfg.label_field)
    if len(categories) != cfg.K:
        raise SystemExit(f"The scheme gives K={len(categories)} categories {categories}, config K={cfg.K}")
    items = read_items(input_path)
    if scfg.splits:
        items = [it for it in items if it.meta.get("split") in set(scfg.splits)]
    groups = group_by_category(items, scfg.label_field)
    counts = {c: len(groups.get(c, [])) for c in categories}
    logger.info("Prefiltered items per category: %s", counts)
    try:
        sessions = build_sessions(groups, categories, n, cfg.T, n_cal, scfg.seed)
    except InsufficientItemsError as exc:
        logger.error("%s", exc)
        sys.exit(2)

    write_sessions(layout.sessions, sessions)
    summary = {
        "input": str(input_path),
        "input_sha256": file_sha256(input_path),
        "categories": categories,
        "label_field": scfg.label_field,
        "K": cfg.K,
        "T": cfg.T,
        "sessions_per_category": n,
        "calibration_tuples": n_cal,
        "evaluation_tuples": n - n_cal,
        "seed": scfg.seed,
        "available_per_category": counts,
        "sessions_per_split": dict(Counter(s.split for s in sessions)),
        "sessions_sha256": file_sha256(layout.sessions),
    }
    write_text_atomic(layout.sessions_summary, json.dumps(summary, indent=2))
    logger.info("Wrote %d sessions to %s", len(sessions), layout.sessions)


if __name__ == "__main__":
    main()
