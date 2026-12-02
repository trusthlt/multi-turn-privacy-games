# Batched text generation with a resumable on-disk cache.
from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

from privseq.io import append_jsonl, canonical_json, iter_jsonl, safe_name, sha256_hex

logger = logging.getLogger(__name__)

Message = dict[str, str]
Prompt = str | list[Message]


@dataclass(frozen=True)
class SamplingParams:
    """Decoding settings. All fields are part of the cache key.

    With temperature > 0 the first sampled output is cached and reused; vary
    `seed` to get a different cached sample of the same prompt.
    """

    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 256
    seed: int | None = None
    stop: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "stop": list(self.stop),
        }


def to_messages(prompt: Prompt) -> list[Message]:
    """Normalise a prompt to a list of chat messages."""
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    if not isinstance(prompt, list) or not prompt:
        raise TypeError(f"Prompt must be a string or a non-empty list of messages, got {prompt!r}")
    messages = []
    for m in prompt:
        if not isinstance(m, dict) or "role" not in m or "content" not in m:
            raise TypeError(f"Each message needs 'role' and 'content', got {m!r}")
        messages.append({"role": str(m["role"]), "content": str(m["content"])})
    return messages


def cache_key(model: str, messages: list[Message], params: SamplingParams) -> str:
    """sha256 of the canonical JSON of (model, prompt, sampling params)."""
    payload = {"model": model, "prompt": messages, "params": params.to_dict()}
    return sha256_hex(canonical_json(payload))


class Backend(Protocol):
    """What LLMClient needs from a backend."""

    model_name: str

    def generate(self, prompts: list[list[Message]], params: SamplingParams) -> list[str]:
        """Return one completion per prompt, in the same order."""
        ...

    def close(self) -> None:
        """Release resources (GPU memory). Safe to call more than once."""
        ...


class MockBackend:
    """Deterministic backend for tests.

    Args:
        model_name: name used in cache keys.
        respond: optional function messages -> completion. The default returns
            'mock::<hash>' derived from model, prompt and params.
        fail_after: if set, raise RuntimeError once this many prompts have been
            answered in total (used to test resumability after a crash).
    """

    def __init__(
        self,
        model_name: str = "mock-model",
        respond: Callable[[list[Message]], str] | None = None,
        fail_after: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.respond = respond
        self.fail_after = fail_after
        self.num_calls = 0
        self.prompts_seen: list[list[Message]] = []

    def generate(self, prompts: list[list[Message]], params: SamplingParams) -> list[str]:
        self.num_calls += 1
        outputs = []
        for messages in prompts:
            if self.fail_after is not None and len(self.prompts_seen) >= self.fail_after:
                raise RuntimeError("MockBackend: simulated failure")
            self.prompts_seen.append(messages)
            if self.respond is not None:
                outputs.append(self.respond(messages))
            else:
                outputs.append("mock::" + cache_key(self.model_name, messages, params)[:12])
        return outputs

    def close(self) -> None:
        pass


class VLLMBackend:
    """vLLM offline-inference backend.

    vllm is imported, and the model loaded, on the first call to generate(),
    so building a client whose requests are all cached needs no GPU.
    Prompts are formatted with the model tokenizer's chat template.

    Args:
        model_name: Hugging Face id or local path.
        tensor_parallel_size: number of GPUs to shard the model over.
        gpu_memory_utilization: fraction of each GPU's memory vLLM may use.
        max_model_len: optional context-length cap (saves KV-cache memory).
        dtype: model dtype passed to vLLM ('auto', 'bfloat16', ...).
        download_dir: optional Hugging Face download directory.
        engine_kwargs: extra keyword arguments passed to vllm.LLM.
    """

    def __init__(
        self,
        model_name: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int | None = None,
        dtype: str = "auto",
        download_dir: str | None = None,
        engine_kwargs: dict | None = None,
    ) -> None:
        self.model_name = model_name
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.dtype = dtype
        self.download_dir = download_dir
        self.engine_kwargs = dict(engine_kwargs or {})
        self._llm = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        from vllm import LLM  # lazy: vllm is an optional [gpu] dependency

        logger.info(
            "Loading %s with vLLM (tp=%d, gpu_mem=%.2f)",
            self.model_name, self.tensor_parallel_size, self.gpu_memory_utilization,
        )
        kwargs = dict(
            model=self.model_name,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            dtype=self.dtype,
        )
        if self.max_model_len is not None:
            kwargs["max_model_len"] = self.max_model_len
        if self.download_dir is not None:
            kwargs["download_dir"] = self.download_dir
        kwargs.update(self.engine_kwargs)
        self._llm = LLM(**kwargs)
        self._tokenizer = self._llm.get_tokenizer()

    def format_prompt(self, messages: list[Message]) -> str:
        """Apply the tokenizer's chat template and add the generation prompt."""
        self._ensure_loaded()
        return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, prompts: list[list[Message]], params: SamplingParams) -> list[str]:
        self._ensure_loaded()
        from vllm import SamplingParams as VllmSamplingParams

        vllm_params = VllmSamplingParams(
            temperature=params.temperature,
            top_p=params.top_p,
            max_tokens=params.max_tokens,
            seed=params.seed,
            stop=list(params.stop) or None,
        )
        texts = [self.format_prompt(m) for m in prompts]
        results = self._llm.generate(texts, vllm_params, use_tqdm=False)
        return [r.outputs[0].text for r in results]

    def close(self) -> None:
        if self._llm is None:
            return
        logger.info("Releasing vLLM model %s", self.model_name)
        self._llm = None
        self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class LLMClient:
    """Cached, batched, resumable generation on top of a backend.

    Args:
        backend: a VLLMBackend, MockBackend or anything with the Backend interface.
        cache_dir: root cache directory; the file is <cache_dir>/llm/<model>.jsonl.
        batch_size: prompts sent to the backend per call.
        flush_every: append new completions to disk after this many.
    """

    def __init__(
        self,
        backend: Backend,
        cache_dir: str | Path,
        batch_size: int = 64,
        flush_every: int = 256,
    ) -> None:
        if batch_size < 1 or flush_every < 1:
            raise ValueError("batch_size and flush_every must be >= 1")
        self.backend = backend
        self.model_name = backend.model_name
        self.batch_size = batch_size
        self.flush_every = flush_every
        self.cache_path = Path(cache_dir) / "llm" / f"{safe_name(self.model_name)}.jsonl"
        self._cache: dict[str, str] = {}
        self._pending: list[dict] = []
        self.num_hits = 0
        self.num_misses = 0
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for row in iter_jsonl(self.cache_path, skip_bad_lines=True):
            if "key" in row and "output" in row:
                self._cache[row["key"]] = row["output"]
        logger.info("LLM cache %s: %d entries", self.cache_path, len(self._cache))

    def __len__(self) -> int:
        return len(self._cache)

    def is_cached(self, prompt: Prompt, params: SamplingParams = SamplingParams()) -> bool:
        return cache_key(self.model_name, to_messages(prompt), params) in self._cache

    def flush(self) -> None:
        """Append pending completions to the cache file."""
        if not self._pending:
            return
        append_jsonl(self.cache_path, self._pending)
        logger.debug("Flushed %d completions to %s", len(self._pending), self.cache_path)
        self._pending = []

    def generate(self, prompts: Sequence[Prompt], params: SamplingParams = SamplingParams()) -> list[str]:
        """Return one completion per prompt, using the cache wherever possible.

        Duplicate prompts in the same call are sent only once.
        """
        messages_list = [to_messages(p) for p in prompts]
        keys = [cache_key(self.model_name, m, params) for m in messages_list]

        todo: dict[str, list[Message]] = {}
        for key, messages in zip(keys, messages_list):
            if key not in self._cache and key not in todo:
                todo[key] = messages
        hits = len(keys) - sum(1 for k in keys if k in todo)
        self.num_hits += hits
        self.num_misses += len(todo)
        logger.info(
            "%s: %d prompts, %d cached, %d to generate", self.model_name, len(keys), hits, len(todo)
        )

        if todo:
            self._run(list(todo.items()), params)
        return [self._cache[k] for k in keys]

    def generate_one(self, prompt: Prompt, params: SamplingParams = SamplingParams()) -> str:
        return self.generate([prompt], params)[0]

    def _run(self, todo: list[tuple[str, list[Message]]], params: SamplingParams) -> None:
        start = time.perf_counter()
        done = 0
        since_flush = 0
        n_batches = (len(todo) + self.batch_size - 1) // self.batch_size
        try:
            for b in range(n_batches):
                batch = todo[b * self.batch_size:(b + 1) * self.batch_size]
                t0 = time.perf_counter()
                outputs = self.backend.generate([m for _, m in batch], params)
                if len(outputs) != len(batch):
                    raise RuntimeError(
                        f"Backend returned {len(outputs)} outputs for {len(batch)} prompts"
                    )
                for (key, messages), output in zip(batch, outputs):
                    self._cache[key] = output
                    self._pending.append({
                        "key": key,
                        "model": self.model_name,
                        "prompt": messages,
                        "params": params.to_dict(),
                        "output": output,
                    })
                done += len(batch)
                since_flush += len(batch)
                if since_flush >= self.flush_every:
                    self.flush()
                    since_flush = 0
                dt = time.perf_counter() - t0
                logger.info(
                    "%s: batch %d/%d, %d prompts in %.2fs (%.1f prompts/s), %d/%d done",
                    self.model_name, b + 1, n_batches, len(batch), dt,
                    len(batch) / dt if dt > 0 else float("inf"), done, len(todo),
                )
        finally:
            self.flush()
            total = time.perf_counter() - start
            logger.info(
                "%s: generated %d completions in %.2fs (%.1f prompts/s)",
                self.model_name, done, total, done / total if total > 0 else float("inf"),
            )

    def close(self) -> None:
        """Flush the cache and release the backend."""
        self.flush()
        self.backend.close()
