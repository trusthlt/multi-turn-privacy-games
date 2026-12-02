# Sentence-embedding wrapper with an on-disk cache, plus cosine helpers.
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from privseq.io import safe_name, sha256_hex

logger = logging.getLogger(__name__)

# An encoder maps a list of texts to an (n, d) array.
EncoderFn = Callable[[list[str]], np.ndarray]


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale each row to unit L2 norm (zero rows stay zero)."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between rows of `a` (n, d) and rows of `b` (m, d) -> (n, m).

    1-D inputs are treated as a single row; the result keeps the 2-D shape.
    """
    a2 = normalize_rows(np.atleast_2d(a))
    b2 = normalize_rows(np.atleast_2d(b))
    return a2 @ b2.T


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1 - cosine similarity, shape (n, m). Values lie in [0, 2]."""
    return 1.0 - cosine_similarity(a, b)


def text_key(text: str) -> str:
    """Cache key of a text (the model is part of the cache directory)."""
    return sha256_hex(text)


class Embedder:
    """Cached sentence-transformers embeddings.

    Args:
        model_name: sentence-transformers model id or path.
        cache_dir: root cache directory.
        device: torch device for the model ('cpu' by default).
        batch_size: encoding batch size.
        shard_size: rows per cache shard written to disk.
        encoder: optional function texts -> (n, d) array used instead of
            loading sentence-transformers (for tests or custom models).
    """

    def __init__(
        self,
        model_name: str,
        cache_dir: str | Path,
        device: str = "cpu",
        batch_size: int = 64,
        shard_size: int = 4096,
        encoder: EncoderFn | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.shard_size = shard_size
        self.cache_dir = Path(cache_dir) / "embed" / safe_name(model_name)
        self._encoder = encoder
        self._vectors: dict[str, np.ndarray] = {}
        self._load_cache()

    def _shard_paths(self) -> list[Path]:
        if not self.cache_dir.exists():
            return []
        return sorted(self.cache_dir.glob("shard_*.npz"))

    def _load_cache(self) -> None:
        for path in self._shard_paths():
            with np.load(path, allow_pickle=False) as data:
                for key, vec in zip(data["keys"], data["vectors"]):
                    self._vectors[str(key)] = vec
        if self._vectors:
            logger.info("Embedding cache %s: %d vectors", self.cache_dir, len(self._vectors))

    def _get_encoder(self) -> EncoderFn:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer  # lazy: heavy import

            logger.info("Loading sentence-transformers model %s on %s", self.model_name, self.device)
            model = SentenceTransformer(self.model_name, device=self.device)

            def encode(texts: list[str]) -> np.ndarray:
                return model.encode(
                    texts,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )

            self._encoder = encode
        return self._encoder

    def _write_shard(self, keys: list[str], vectors: np.ndarray) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        index = len(self._shard_paths())
        path = self.cache_dir / f"shard_{index:05d}.npz"
        tmp = self.cache_dir / f"shard_{index:05d}.tmp.npz"
        np.savez(tmp, keys=np.array(keys), vectors=vectors.astype(np.float32))
        os.replace(tmp, path)

    def __len__(self) -> int:
        return len(self._vectors)

    def embed(self, texts: Sequence[str], normalize: bool = True) -> np.ndarray:
        """Return an (n, d) float32 array of embeddings, one row per text.

        Args:
            texts: texts to embed (duplicates are encoded once).
            normalize: if True, rows are unit-normalised.
        """
        keys = [text_key(t) for t in texts]
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts):
            if key not in self._vectors and key not in missing:
                missing[key] = text
        logger.info(
            "%s: %d texts, %d cached, %d to encode",
            self.model_name, len(keys), len(keys) - sum(k in missing for k in keys), len(missing),
        )
        if missing:
            self._encode_missing(list(missing.items()))
        if not keys:
            return np.zeros((0, 0), dtype=np.float32)
        out = np.stack([self._vectors[k] for k in keys]).astype(np.float32)
        return normalize_rows(out) if normalize else out

    def _encode_missing(self, missing: list[tuple[str, str]]) -> None:
        encoder = self._get_encoder()
        start = time.perf_counter()
        for i in range(0, len(missing), self.shard_size):
            chunk = missing[i:i + self.shard_size]
            vectors = np.asarray(encoder([t for _, t in chunk]), dtype=np.float32)
            if vectors.shape[0] != len(chunk):
                raise RuntimeError(f"Encoder returned {vectors.shape[0]} rows for {len(chunk)} texts")
            chunk_keys = [k for k, _ in chunk]
            self._write_shard(chunk_keys, vectors)
            for key, vec in zip(chunk_keys, vectors):
                self._vectors[key] = vec
        total = time.perf_counter() - start
        logger.info(
            "%s: encoded %d texts in %.2fs (%.1f texts/s)",
            self.model_name, len(missing), total, len(missing) / total if total > 0 else float("inf"),
        )
