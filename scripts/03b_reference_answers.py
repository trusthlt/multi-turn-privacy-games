#!/usr/bin/env python
# Public-reference items and answers for scoring_mode public_reference (Appendix C.2).
from __future__ import annotations

import argparse
import hashlib
import logging

from privseq.config import add_config_arguments, config_from_args
from privseq.cost.public_reference import (
    PublicReferenceCostBuilder,
    answer_reference_items,
    select_reference_items,
)
from privseq.data.items import read_items
from privseq.data.sessions import SessionTable
from privseq.io import read_jsonl
from privseq.layout import add_layout_arguments, layout_from_args
from privseq.llm.factory import add_backend_arguments, make_client, make_embedder
from privseq.logging_utils import setup_logging
from privseq.pool.cache_answers import load_pool_answers

logger = logging.getLogger("03b_reference_answers")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public-reference items and answers for scoring_mode public_reference (Appendix C.2).", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument(
        "--skip-table", action="store_true",
        help="Only select and answer the reference items; do not compute q_pub_raw.npz.",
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

    sessions = SessionTable.from_file(layout.sessions)
    seeds = {row["item_id"] for row in read_jsonl(layout.pool_seeds)}
    excluded = sessions.all_item_ids() | seeds
    labeled = read_items(layout.labeled_items)
    refs = select_reference_items(
        labeled, sessions.category_names, excluded, cfg.cost.reference_per_category, cfg.cost.reference_seed,
        label_field=cfg.sessions.label_field, splits=cfg.pool.seed_splits,
    )
    assert not ({it.id for _, it in refs} & excluded)
    logger.info("Selected %d reference items (%d per category)", len(refs), cfg.cost.reference_per_category)

    client = make_client(args, cfg, cfg.models.external, "external", mock_respond)
    by_cat = answer_reference_items(
        refs, sessions.category_names, client, layout.reference_items, layout.reference_answers,
        casehold_words=cfg.pool.casehold_seed_words,
    )
    client.close()
    logger.info("Wrote %s and %s", layout.reference_items, layout.reference_answers)

    if args.skip_table:
        return
    if not layout.pool_answers.exists():
        logger.warning("No pool answers at %s yet (run 03_cache_answers.py); q_pub_raw.npz not written", layout.pool_answers)
        return
    builder = PublicReferenceCostBuilder.from_answers(load_pool_answers(layout.pool_answers), by_cat, make_embedder(args, cfg))
    builder.save_npz(layout.reference_q_raw, sessions.category_names)
    raw = builder.raw_q(sorted(load_pool_answers(layout.pool_answers)))
    logger.info(
        "Wrote %s: raw Q_pub min %.4f, mean %.4f, max %.4f", layout.reference_q_raw, raw.min(), raw.mean(), raw.max()
    )


if __name__ == "__main__":
    main()
