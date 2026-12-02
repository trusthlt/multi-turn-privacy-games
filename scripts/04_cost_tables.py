#!/usr/bin/env python
# OPTIONAL eager precompute of oracle judge calls (Appendix C.2).
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np

from privseq.config import add_config_arguments, config_from_args
from privseq.cost.builders import oracle_shortcut
from privseq.cost.oracle import OracleCostBuilder, OracleScorer, mock_judge_respond
from privseq.data.items import read_items
from privseq.data.sessions import SessionTable
from privseq.layout import add_layout_arguments, layout_from_args
from privseq.llm.factory import add_backend_arguments, make_client, make_embedder
from privseq.logging_utils import setup_logging
from privseq.pool.build import FILLER, KINDS, read_pool
from privseq.pool.cache_answers import load_pool_answers

logger = logging.getLogger("04_cost_tables")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OPTIONAL eager precompute of oracle judge calls (Appendix C.2).", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument(
        "--split", choices=["all", "calibration", "evaluation"], default="all",
        help="Which tuples to judge. Default: all.",
    )
    parser.add_argument(
        "--tuples", type=int, nargs="+", default=None, help="Only these tuple ids (overrides --split). Default: all."
    )
    parser.add_argument(
        "--pool", default=None,
        help="Pool JSONL whose entries are judged (a subset judges fewer pairs). Default: <work-dir>/pool/pool.jsonl.",
    )
    parser.add_argument(
        "--kinds", nargs="+", choices=list(KINDS), default=["rewrite"],
        help="Pool entry kinds to precompute (filler entries are scored 0 without calls). Default: rewrite.",
    )
    parser.add_argument("--no-dense", action="store_true", help="Do not write cost/oracle_q_task.npz.")
    add_backend_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    if cfg.scoring_mode != "oracle":
        logger.info("scoring_mode=%s: no judge calls needed (see 03b_reference_answers.py)", cfg.scoring_mode)
        return
    layout = layout_from_args(args, cfg)
    sessions = SessionTable.from_file(layout.sessions)
    wanted = sessions.all_item_ids()
    items = {it.id: it for it in read_items(layout.labeled_items) if it.id in wanted}
    entries = read_pool(Path(args.pool) if args.pool else layout.pool_file(None))
    filler_ids = [e.pool_id for e in entries if e.kind == FILLER]
    entries = [e for e in entries if e.kind in set(args.kinds)]
    pool_ids = [e.pool_id for e in entries]
    pool_answers = load_pool_answers(layout.pool_answers, entries)

    tuple_ids = args.tuples if args.tuples is not None else sessions.tuple_ids(None if args.split == "all" else args.split)
    judge_model = cfg.models.judge or cfg.models.generator
    judge = make_client(args, cfg, judge_model, "judge", mock_judge_respond)
    shortcut = oracle_shortcut(cfg)
    embedder = make_embedder(args, cfg) if (cfg.cost.sim_weight > 0 or shortcut is not None) else None
    scorer = OracleScorer(items, judge, layout.judge_cache, embedder, cfg.cost.sim_weight, shortcut_cos=shortcut)
    builder = OracleCostBuilder(scorer, sessions, pool_answers, filler_ids=filler_ids)
    logger.info(
        "Judging %d pool entries (kinds %s) x %d tuples x T=%d x K=%d with %s (%d cached judgments, shortcut %s)",
        len(pool_ids), args.kinds, len(tuple_ids), sessions.T, sessions.K, judge_model, len(scorer.cache), shortcut,
    )
    new = builder.precompute(tuple_ids, pool_ids)
    judge.close()
    logger.info("%d new judgments; cache now holds %d", new, len(scorer.cache))

    if not args.no_dense:
        q = builder.dense_q_task(tuple_ids, pool_ids)
        path = layout.cost_dir / "oracle_q_task.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, q=q, tuple_ids=np.array(tuple_ids), pool_ids=np.array(pool_ids),
                            categories=np.array(sessions.category_names))
        os.replace(tmp, path)
        logger.info("Wrote %s: shape %s, mean Q_task %.4f", path, q.shape, float(q.mean()) if q.size else float("nan"))
    builder.log_stats("04_cost_tables")


if __name__ == "__main__":
    main()
