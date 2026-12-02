# Shared command-line plumbing for scripts that call LLMs or the embedder.
from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
from typing import Callable

import numpy as np

from privseq.config import Config
from privseq.llm.client import LLMClient, Message, MockBackend, VLLMBackend
from privseq.llm.embed import Embedder

logger = logging.getLogger(__name__)

SPEC_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"


def add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the flags shared by every LLM-calling script."""
    parser.add_argument(
        "--backend",
        choices=["vllm", "mock"],
        default="vllm",
        help="'vllm' runs the models on GPU; 'mock' uses deterministic fake outputs and a hash "
        "embedder (smoke tests, separate cache under <cache_dir>/mock). Default: vllm.",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Prompts per backend call. Default: 256.")
    parser.add_argument(
        "--flush-every", type=int, default=512, help="Append new completions to the cache every N. Default: 512."
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="vLLM tensor parallel size (for example 2 to split a 70B-class model over two GPUs). Default: 1.",
    )
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=0.9, help="Fraction of GPU memory vLLM may use. Default: 0.9."
    )
    parser.add_argument(
        "--max-model-len", type=int, default=None, help="Optional vLLM context-length cap. Default: the model's own."
    )
    parser.add_argument(
        "--embed-device", default="cpu", help="Torch device for the sentence embedder (cpu, cuda). Default: cpu."
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING). Default: INFO.")


def cache_root(cfg: Config, args: argparse.Namespace) -> Path:
    """The LLM/embedding cache root; mock runs get their own sub-directory."""
    root = Path(cfg.paths.cache_dir)
    return root / "mock" if args.backend == "mock" else root


def make_client(
    args: argparse.Namespace,
    cfg: Config,
    model: str | None,
    role: str,
    mock_respond: Callable[[list[Message]], str] | None = None,
    tensor_parallel_size: int | None = None,
) -> LLMClient:
    """A cached LLMClient for `model` (config role `role`, used in error messages)."""
    if not model:
        raise SystemExit(f"models.{role} is not set in the config (use --set models.{role}=...)")
    if args.backend == "mock":
        backend = MockBackend(model_name=model, respond=mock_respond)
    else:
        backend = VLLMBackend(
            model_name=model,
            tensor_parallel_size=tensor_parallel_size or args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
        )
    return LLMClient(backend, cache_dir=cache_root(cfg, args), batch_size=args.batch_size, flush_every=args.flush_every)


def hash_encoder(dim: int = 32) -> Callable[[list[str]], np.ndarray]:
    """Deterministic fake encoder: a bag of hashed lower-case words (similar texts get similar vectors)."""

    def encode(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                h = int(hashlib.sha256(word.encode("utf-8")).hexdigest()[:8], 16)
                out[i, h % dim] += 1.0
            out[i, 0] += 1e-3  # avoid all-zero rows for empty texts
        return out

    return encode


def make_embedder(args: argparse.Namespace, cfg: Config) -> Embedder:
    """The cached embedder of models.embedder (hash encoder with --backend mock)."""
    model = cfg.models.embedder or SPEC_EMBEDDER
    if model != SPEC_EMBEDDER:
        logger.warning("models.embedder is %s; the paper uses %s for all pool/cost embeddings", model, SPEC_EMBEDDER)
    if args.backend == "mock":
        return Embedder(model, cache_dir=cache_root(cfg, args), encoder=hash_encoder())
    return Embedder(model, cache_dir=cache_root(cfg, args), device=args.embed_device)
