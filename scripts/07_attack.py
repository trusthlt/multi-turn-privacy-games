#!/usr/bin/env python
# Text and NLI adversaries on the released transcripts (Appendix C.3).
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from privseq.config import add_config_arguments, config_from_args
from privseq.data.sessions import SessionTable
from privseq.eval.nli_adversary import NLI_MODEL, make_zero_shot_pipeline, nli_attack
from privseq.eval.text_adversary import (
    ADVERSARY_PARAMS,
    CategoryParser,
    adversary_synonyms,
    attack,
    summarize_attack,
    text_tiers,
    tier_attack_dir,
)
from privseq.eval.trajectory import (
    discover_mechanisms,
    importance_weights,
    iter_trajectories,
    prior_weights,
    trajectory_dir,
)
from privseq.io import write_jsonl_atomic, write_text_atomic
from privseq.layout import add_layout_arguments, layout_from_args, scheme_path_from_args
from privseq.llm.factory import add_backend_arguments, make_client
from privseq.logging_utils import setup_logging
from privseq.pool.build import read_pool

logger = logging.getLogger("07_attack")

ATTACKS = ("text", "nli")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Text and NLI adversaries on the released transcripts (Appendix C.3).", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument("--run-dir", default=None, help="Run directory. Default: Config.output_path().")
    parser.add_argument(
        "--mechanisms", nargs="+", default=None,
        help="Mechanisms to attack. Default: every directory under <run-dir>/trajectories/.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Release seeds. Default: seeds from the config.")
    parser.add_argument(
        "--split", choices=["all", "calibration", "evaluation"], default="evaluation",
        help="Only sessions of this split. Default: evaluation.",
    )
    parser.add_argument(
        "--per-turn", action="store_true",
        help="Also attack every transcript prefix (turns 1..n); text adversary only. Default: off.",
    )
    parser.add_argument(
        "--adversaries", nargs="+", choices=list(ATTACKS), default=None,
        help="Adversaries to run. Default: the text / nli entries of the config `adversaries`, else text.",
    )
    parser.add_argument(
        "--tiers", nargs="+", default=None, metavar="SHORT",
        help="Text-adversary tiers to run, by short name (e.g. llama-3.2-3b, see privseq.config.model_short_name). "
        "Default: every tier of models.text_adversary.",
    )
    parser.add_argument(
        "--nli-device", default="cuda",
        help="Device of the NLI pipeline (cuda, cuda:1, cpu, or a GPU index). Default: cuda.",
    )
    parser.add_argument("--nli-batch-size", type=int, default=16, help="Transcripts per NLI pipeline call. Default: 16.")
    parser.add_argument("--nli-model", default=NLI_MODEL, help=f"Zero-shot NLI model. Default: {NLI_MODEL}.")
    add_backend_arguments(parser)
    return parser.parse_args()


def select_tiers(tiers: list[tuple[str, str]], wanted: list[str] | None) -> list[tuple[str, str]]:
    """The configured (short, model) tiers named in `wanted` (config order); all of them when None."""
    if wanted is None:
        return list(tiers)
    known = [short for short, _ in tiers]
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise SystemExit(f"--tiers {unknown} are not configured tiers; models.text_adversary gives {known}")
    return [(short, model) for short, model in tiers if short in set(wanted)]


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
    # the session categories (the parents with label_field parent_category), never the scheme children
    categories = sessions.category_names
    parser = CategoryParser(categories, adversary_synonyms(scheme_path_from_args(args, cfg), categories))
    pool_texts = {e.pool_id: e.text for e in read_pool(layout.pool_file(None))}
    weights = None if cfg.prior.kind == "uniform" else importance_weights(prior_weights(cfg))
    adversaries = args.adversaries or ([a for a in ATTACKS if a in cfg.adversaries] or ["text"])

    def trajectories_of(mech: str, seed: int):
        if not trajectory_dir(run_dir, mech, seed).exists():
            logger.warning("No trajectories for %s seed %d; skipped", mech, seed)
            return None
        return [
            tr for tr in iter_trajectories(run_dir, mech, seed)
            if args.split == "all" or sessions.by_id[tr.session_id].split == args.split
        ]

    def run_attack(name: str, root: Path, run_one) -> None:
        overall = {}
        for mech in mechanisms:
            for seed in seeds:
                trajs = trajectories_of(mech, seed)
                if trajs is None:
                    continue
                records = run_one(trajs)
                summary = summarize_attack(records, weights)
                out = root / mech / f"seed_{seed}"
                write_jsonl_atomic(out / "results.jsonl", records)
                write_text_atomic(out / "summary.json", json.dumps(summary, indent=2))
                overall.setdefault(mech, {})[f"seed_{seed}"] = summary
                logger.info("%s seed %d: %s accuracy %.4f (%d unparsed)",
                            mech, seed, name, summary["accuracy"], summary["n_unparsed"])
        write_text_atomic(root / "summary.json", json.dumps(overall, indent=2))

    if "text" in adversaries:
        tiers = text_tiers(cfg.models)
        selected = select_tiers(tiers, args.tiers)
        for short, model in selected:
            client = make_client(args, cfg, model, "text_adversary", lambda m: categories[0])
            # n_tiers = number of CONFIGURED tiers, so --tiers does not move the output directory
            run_attack(f"text adversary {short}", tier_attack_dir(run_dir, short, len(tiers)),
                       lambda trajs: attack(trajs, categories, client, parser, pool_texts, args.per_turn,
                                            ADVERSARY_PARAMS))
            client.close()
    if "nli" in adversaries:
        device = int(args.nli_device) if str(args.nli_device).isdigit() else args.nli_device
        pipe = make_zero_shot_pipeline(args.nli_model, device=device, mock=args.backend == "mock")
        run_attack("NLI adversary", run_dir / "attacks" / "nli",
                   lambda trajs: nli_attack(trajs, categories, pipe, pool_texts, args.nli_batch_size))


if __name__ == "__main__":
    main()
