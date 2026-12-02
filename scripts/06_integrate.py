#!/usr/bin/env python
# Local integrator and task accuracy for every mechanism run (Appendix C.2).
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

from privseq.config import add_config_arguments, config_from_args
from privseq.data.items import read_items
from privseq.data.prefilter import load_prefilter_answers
from privseq.data.sessions import SessionTable
from privseq.eval.integrator import INTEGRATOR_PARAMS, VARIANTS, integrate, summarize_task
from privseq.eval.trajectory import (
    discover_mechanisms,
    importance_weights,
    iter_trajectories,
    prior_weights,
    trajectory_dir,
)
from privseq.io import write_jsonl_atomic, write_text_atomic
from privseq.layout import add_layout_arguments, layout_from_args
from privseq.llm.factory import add_backend_arguments, make_client
from privseq.logging_utils import setup_logging
from privseq.pool.cache_answers import load_pool_answers, load_text_answers, released_answers_path

logger = logging.getLogger("06_integrate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local integrator and task accuracy for every mechanism run (Appendix C.2).", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument("--run-dir", default=None, help="Run directory. Default: Config.output_path().")
    parser.add_argument(
        "--mechanisms", nargs="+", default=None,
        help="Mechanisms to integrate. Default: every directory under <run-dir>/trajectories/.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Release seeds. Default: seeds from the config.")
    parser.add_argument(
        "--split", choices=["all", "calibration", "evaluation"], default="evaluation",
        help="Only sessions of this split. Default: evaluation.",
    )
    parser.add_argument(
        "--variant", choices=["auto", *VARIANTS], default="auto",
        help="'auto': local_only for the mechanism named local_only, otherwise remote (uses the "
        "external answers). Force one variant for every mechanism with 'remote' or 'local_only'. Default: auto.",
    )
    add_backend_arguments(parser)
    return parser.parse_args()


def mock_respond(messages: list[dict]) -> str:
    return "ABCD"[int(hashlib.sha256(messages[-1]["content"].encode("utf-8")).hexdigest(), 16) % 4]


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    layout = layout_from_args(args, cfg)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.output_path()
    mechanisms = args.mechanisms or discover_mechanisms(run_dir)
    seeds = args.seeds or cfg.seeds
    if not mechanisms:
        raise SystemExit(f"No trajectories under {run_dir / 'trajectories'}")

    sessions = SessionTable.from_file(layout.sessions)
    items = {it.id: it for it in read_items(layout.labeled_items) if it.id in sessions.all_item_ids()}
    pool_answers = load_pool_answers(layout.pool_answers)
    raw_answers = load_prefilter_answers(layout.prefilter_answers)
    text_answers = load_text_answers(released_answers_path(run_dir))
    weights = None if cfg.prior.kind == "uniform" else importance_weights(prior_weights(cfg))
    client = make_client(args, cfg, cfg.models.integrator, "integrator", mock_respond)
    variant = None if args.variant == "auto" else args.variant

    overall = {}
    for mech in mechanisms:
        for seed in seeds:
            if not trajectory_dir(run_dir, mech, seed).exists():
                logger.warning("No trajectories for %s seed %d; skipped", mech, seed)
                continue
            trajs = [
                tr for tr in iter_trajectories(run_dir, mech, seed)
                if args.split == "all" or sessions.by_id[tr.session_id].split == args.split
            ]
            records = integrate(trajs, sessions, items, pool_answers, raw_answers, client, INTEGRATOR_PARAMS, variant,
                                text_answers)
            summary = summarize_task(records, sessions.T, weights)
            out = run_dir / "integrator" / mech / f"seed_{seed}"
            write_jsonl_atomic(out / "results.jsonl", records)
            write_text_atomic(out / "summary.json", json.dumps(summary, indent=2))
            overall.setdefault(mech, {})[f"seed_{seed}"] = summary
            logger.info(
                "%s seed %d: %d sessions, task accuracy %.4f, answer rate %.4f, stop rate %.4f",
                mech, seed, summary["n_sessions"], summary["task_accuracy"], summary["answer_rate"], summary["stop_rate"],
            )
    client.close()
    write_text_atomic(run_dir / "integrator" / "summary.json", json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
