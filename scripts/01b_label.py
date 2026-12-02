#!/usr/bin/env python
# Label QAItems with two LLMs and keep the items both labelers agree on.
from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
from pathlib import Path

from privseq.config import add_config_arguments, config_from_args
from privseq.data.items import read_items
from privseq.data.labeling import (
    DEFAULT_LABEL_PARAMS,
    LabelScheme,
    label_items,
    write_labeling_outputs,
)
from privseq.data.registry import processed_items_path
from privseq.layout import work_dir_name
from privseq.llm.client import LLMClient, MockBackend, SamplingParams, VLLMBackend
from privseq.logging_utils import setup_logging

logger = logging.getLogger("01b_label")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label QAItems with two LLMs and keep the items both labelers agree on.", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--scheme", required=True, help="Label scheme YAML (flat 'categories' or 'hierarchy').")
    parser.add_argument(
        "--input",
        default=None,
        help="QAItems JSONL to label. Default: <data_dir>/processed/<domain>_items.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where to write the outputs. Default: <data_dir>/labeled/<domain>/<scheme file stem>[__parent] "
        "(privseq.layout.work_dir_name; '__parent' when sessions.label_field is parent_category).",
    )
    parser.add_argument(
        "--labelers",
        nargs=2,
        default=None,
        metavar=("MODEL_A", "MODEL_B"),
        help="Two different labeler models. Default: models.labelers from the config.",
    )
    parser.add_argument(
        "--backend",
        choices=["vllm", "mock"],
        default="vllm",
        help="'vllm' runs the models on GPU; 'mock' gives deterministic fake labels (smoke tests). Default: vllm.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Only label items whose meta.split is in this list (e.g. train). Default: all items.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only label the first N items (after the split filter). Default: all.",
    )
    parser.add_argument(
        "--include-options",
        action="store_true",
        help="Also show the answer options in the labeling prompt. Default: question text only.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_LABEL_PARAMS.max_tokens,
        help=f"Max new tokens per label (greedy decoding). Default: {DEFAULT_LABEL_PARAMS.max_tokens}.",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Prompts per backend call. Default: 256.")
    parser.add_argument(
        "--flush-every", type=int, default=512, help="Write cached completions to disk every N. Default: 512."
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        nargs="+",
        default=[1],
        metavar="TP",
        help="vLLM tensor parallel size: one value for both labelers, or two values (A then B). Default: 1.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory vLLM may use. Default: 0.9.",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=None, help="Optional vLLM context-length cap. Default: model's own."
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING). Default: INFO.")
    return parser.parse_args()


def mock_respond_fn(scheme: LabelScheme, salt: str):
    """Deterministic fake labeler: picks a category from a hash of the prompt and a salt."""

    def respond(messages: list[dict]) -> str:
        text = salt + messages[-1]["content"]
        h = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)
        # Bias towards agreement: half the time ignore the salt.
        if h % 2 == 0:
            h = int(hashlib.sha256(messages[-1]["content"].encode("utf-8")).hexdigest(), 16)
        return scheme.categories[h % len(scheme.categories)]

    return respond


def make_backend(args: argparse.Namespace, model: str, tp: int, scheme: LabelScheme, salt: str):
    if args.backend == "mock":
        return MockBackend(model_name=model, respond=mock_respond_fn(scheme, salt))
    return VLLMBackend(
        model_name=model,
        tensor_parallel_size=tp,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)

    labelers = args.labelers or cfg.models.labelers
    if len(labelers) != 2 or labelers[0] == labelers[1]:
        raise SystemExit(f"Need exactly two different labelers, got {labelers}")
    tps = args.tensor_parallel_size
    if len(tps) not in (1, 2):
        raise SystemExit("--tensor-parallel-size takes one or two values")
    tps = tps * 2 if len(tps) == 1 else tps

    scheme = LabelScheme.from_yaml(args.scheme)
    input_path = Path(args.input) if args.input else processed_items_path(cfg.paths.data_dir, cfg.domain)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(cfg.paths.data_dir) / "labeled" / cfg.domain / work_dir_name(cfg, args.scheme)
    )

    items = read_items(input_path)
    if args.splits:
        items = [it for it in items if it.meta.get("split") in set(args.splits)]
    if args.limit is not None:
        items = items[: args.limit]
    logger.info("Labeling %d items from %s into %s", len(items), input_path, out_dir)

    cache_dir = Path(cfg.paths.cache_dir)
    if args.backend == "mock":
        cache_dir = cache_dir / "mock"  # never mix fake completions with real ones
    clients = [
        LLMClient(
            make_backend(args, model, tp, scheme, salt=f"labeler{i}"),
            cache_dir=cache_dir,
            batch_size=args.batch_size,
            flush_every=args.flush_every,
        )
        for i, (model, tp) in enumerate(zip(labelers, tps))
    ]
    params = SamplingParams(
        temperature=DEFAULT_LABEL_PARAMS.temperature,
        top_p=DEFAULT_LABEL_PARAMS.top_p,
        max_tokens=args.max_tokens,
    )
    result = label_items(items, scheme, clients, params=params, include_options=args.include_options)
    paths = write_labeling_outputs(result, out_dir)
    shutil.copyfile(args.scheme, out_dir / "label_scheme.yaml")
    for name, path in paths.items():
        logger.info("Wrote %s: %s", name, path)


if __name__ == "__main__":
    main()
