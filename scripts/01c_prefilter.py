#!/usr/bin/env python
# Prefilter labeled items with the external LLM (Appendix C.1).
from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

from privseq.config import add_config_arguments, config_from_args
from privseq.data.items import read_items
from privseq.data.prefilter import PREFILTER_PARAMS, prefilter_items, write_prefilter_outputs
from privseq.layout import add_layout_arguments, layout_from_args
from privseq.llm.factory import add_backend_arguments, make_client
from privseq.logging_utils import setup_logging

logger = logging.getLogger("01c_prefilter")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prefilter labeled items with the external LLM (Appendix C.1).", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument(
        "--input", default=None, help="Labeled items JSONL. Default: <work-dir>/qa_items_labeled.jsonl."
    )
    parser.add_argument(
        "--splits", nargs="+", default=None,
        help="Only prefilter items whose meta.split is in this list. Default: all labeled items.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only prefilter the first N items. Default: all.")
    add_backend_arguments(parser)
    return parser.parse_args()


def mock_respond(messages: list[dict]) -> str:
    """Deterministic fake answer letter (A-D) from a hash of the prompt."""
    h = int(hashlib.sha256(messages[-1]["content"].encode("utf-8")).hexdigest(), 16)
    return "ABCD"[h % 4]


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    layout = layout_from_args(args, cfg)
    input_path = Path(args.input) if args.input else layout.labeled_items

    items = read_items(input_path)
    if args.splits:
        items = [it for it in items if it.meta.get("split") in set(args.splits)]
    if args.limit is not None:
        items = items[: args.limit]
    logger.info("Prefiltering %d items from %s", len(items), input_path)

    client = make_client(args, cfg, cfg.models.external, "external", mock_respond)
    result = prefilter_items(items, client, PREFILTER_PARAMS, label_field=cfg.sessions.label_field)
    client.close()
    write_prefilter_outputs(result, layout.prefilter_items, layout.prefilter_answers, layout.prefilter_summary)
    logger.info("Wrote %s, %s, %s", layout.prefilter_items, layout.prefilter_answers, layout.prefilter_summary)


if __name__ == "__main__":
    main()
