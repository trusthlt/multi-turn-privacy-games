#!/usr/bin/env python
# Cache the external LLM's answer to every pool entry.
from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

from privseq.config import add_config_arguments, config_from_args
from privseq.layout import add_layout_arguments, layout_from_args
from privseq.llm.factory import add_backend_arguments, make_client
from privseq.logging_utils import setup_logging
from privseq.pool.build import read_pool
from privseq.pool.cache_answers import EXTERNAL_PARAMS, cache_pool_answers

logger = logging.getLogger("03_cache_answers")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache the external LLM's answer to every pool entry.", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument("--pool", default=None, help="Frozen pool JSONL to answer. Default: <work-dir>/pool/pool.jsonl.")
    parser.add_argument(
        "--output", default=None, help="Answers JSONL to write. Default: <work-dir>/pool/answers.jsonl."
    )
    add_backend_arguments(parser)
    return parser.parse_args()


def mock_respond(messages: list[dict]) -> str:
    h = hashlib.sha256(messages[-1]["content"].encode("utf-8")).hexdigest()[:8]
    return f"Mock answer {h}: " + messages[-1]["content"][:80]


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    layout = layout_from_args(args, cfg)
    pool_path = Path(args.pool) if args.pool else layout.pool_file(None)
    out_path = Path(args.output) if args.output else layout.pool_answers
    entries = read_pool(pool_path)
    logger.info("Answering %d pool entries from %s with %s", len(entries), pool_path, cfg.models.external)
    client = make_client(args, cfg, cfg.models.external, "external", mock_respond)
    cache_pool_answers(entries, client, out_path, EXTERNAL_PARAMS)
    client.close()


if __name__ == "__main__":
    main()
