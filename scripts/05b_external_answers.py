#!/usr/bin/env python
# External LLM answers to the texts released by the heuristic baselines (redaction, paraphrase).
from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

from privseq.config import add_config_arguments, config_from_args
from privseq.eval.trajectory import discover_mechanisms, iter_trajectories, trajectory_dir
from privseq.layout import add_layout_arguments
from privseq.llm.factory import add_backend_arguments, make_client
from privseq.logging_utils import setup_logging
from privseq.mechanisms.sequential import TEXT_ANSWER_MECHANISMS
from privseq.pool.cache_answers import EXTERNAL_PARAMS, cache_text_answers, released_answers_path

logger = logging.getLogger("05b_external_answers")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="External LLM answers to the texts released by the heuristic baselines (redaction, paraphrase).", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)  # accepted for a uniform command line; the texts come from the run directory
    parser.add_argument("--run-dir", default=None, help="Run directory. Default: Config.output_path().")
    parser.add_argument(
        "--mechanisms", nargs="+", default=None, choices=list(TEXT_ANSWER_MECHANISMS),
        help="Mechanisms whose released texts to answer. Default: every one of "
        f"{', '.join(TEXT_ANSWER_MECHANISMS)} found under <run-dir>/trajectories/.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Release seeds. Default: seeds from the config.")
    add_backend_arguments(parser)
    return parser.parse_args()


def mock_respond(messages: list[dict]) -> str:
    h = hashlib.sha256(messages[-1]["content"].encode("utf-8")).hexdigest()[:8]
    return f"Mock answer {h}: " + messages[-1]["content"][:80]


def released_texts(run_dir: Path, mechanisms: list[str], seeds: list[int]) -> list[str]:
    texts: list[str] = []
    for mech in mechanisms:
        for seed in seeds:
            if not trajectory_dir(run_dir, mech, seed).exists():
                logger.warning("No trajectories for %s seed %d; skipped", mech, seed)
                continue
            n = 0
            for tr in iter_trajectories(run_dir, mech, seed):
                for rel in tr.released:
                    texts.append(rel.text or "")
                    n += 1
            logger.info("%s seed %d: %d released texts", mech, seed, n)
    return texts


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.output_path()
    seeds = args.seeds or cfg.seeds
    found = discover_mechanisms(run_dir)
    mechanisms = args.mechanisms or [m for m in TEXT_ANSWER_MECHANISMS if m in found]
    if not mechanisms:
        logger.info("No %s trajectories under %s; nothing to answer", "/".join(TEXT_ANSWER_MECHANISMS), run_dir)
        return
    texts = released_texts(run_dir, mechanisms, seeds)
    out_path = released_answers_path(run_dir)
    client = make_client(args, cfg, cfg.models.external, "external", mock_respond)
    _, n_new = cache_text_answers(texts, client, out_path, EXTERNAL_PARAMS)
    client.close()
    logger.info("Wrote %s (%d new answers)", out_path, n_new)


if __name__ == "__main__":
    main()
