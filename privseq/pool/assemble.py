# Per-turn candidate assembly (Appendix C.2).
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from privseq.llm.embed import Embedder, normalize_rows
from privseq.pool.build import DISTANT, FILLER, REWRITE, PoolEntry, dedup_key, load_pool_with_embeddings

logger = logging.getLogger(__name__)

SMALL_QUOTA_FRACTION = 0.1  # generic, distant and filler each
GENERIC_FAR_FRACTION = 0.5


def quotas(M: int) -> dict[str, int]:
    """Bucket sizes for M candidates: {'nearest', 'generic', 'distant', 'filler'}."""
    if M < 1:
        raise ValueError(f"M must be >= 1, got {M}")
    small = int(math.floor(SMALL_QUOTA_FRACTION * M + 0.5))
    small = min(small, M // 3)  # tiny M: never let the small buckets exceed M
    return {"nearest": M - 3 * small, "generic": small, "distant": small, "filler": small}


def assembly_rng(assembly_seed: int, session_id: int, t: int) -> np.random.Generator:
    """The rng the runner passes to assemble() for turn t of a session."""
    return np.random.default_rng([int(assembly_seed), int(session_id), int(t)])


class CandidateAssembler:
    """Deterministic per-turn candidate sets over one frozen pool.

    Args:
        entries: the frozen pool (full pool or a frozen subset).
        embeddings: (len(entries), d) L2-normalised rows, in entry order.
        embedder: cached embedder for released texts that are not pool texts
            (None is allowed if every history text is a pool text).
        M: candidates per turn.
    """

    def __init__(self, entries: Sequence[PoolEntry], embeddings: np.ndarray, embedder: Embedder | None, M: int) -> None:
        if not all(isinstance(e, PoolEntry) for e in entries):
            raise TypeError("entries must be PoolEntry objects from the frozen pool")
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(entries):
            raise ValueError(f"embeddings shape {embeddings.shape} does not match {len(entries)} entries")
        if M > len(entries):
            raise ValueError(f"M={M} exceeds the pool size {len(entries)}")
        self._entries = list(entries)
        self._emb = normalize_rows(embeddings)
        self._embedder = embedder
        self.M = M
        self.quota = quotas(M)
        self._pool_ids = np.array([e.pool_id for e in self._entries], dtype=int)
        self._row_of_id = {e.pool_id: i for i, e in enumerate(self._entries)}
        self._row_of_key = {dedup_key(e.text): i for i, e in enumerate(self._entries)}
        kinds = np.array([e.kind for e in self._entries])
        self._rewrite_rows = np.flatnonzero(kinds == REWRITE)
        self._generic_rows = np.array([i for i in self._rewrite_rows if self._entries[i].generic], dtype=int)
        self._distant_rows = np.flatnonzero(kinds == DISTANT)
        self._filler_rows = np.flatnonzero(kinds == FILLER)
        self.categories = list(dict.fromkeys(self._entries[i].seed_category for i in self._rewrite_rows))
        self._rows_by_cat = {
            c: np.array([i for i in self._rewrite_rows if self._entries[i].seed_category == c], dtype=int)
            for c in self.categories
        }

    @classmethod
    def from_files(
        cls, pool_path: str | Path, embeddings_path: str | Path, embedder: Embedder | None, M: int
    ) -> "CandidateAssembler":
        entries, emb = load_pool_with_embeddings(pool_path, embeddings_path)
        return cls(entries, emb, embedder, M)

    # ------------------------------------------------------------ lookups

    def __len__(self) -> int:
        return len(self._entries)

    def text_of(self, pool_id: int) -> str:
        """Released text of a pool entry (what the runner appends to the history)."""
        return self._entries[self._row_of_id[int(pool_id)]].text

    def entry(self, pool_id: int) -> PoolEntry:
        return self._entries[self._row_of_id[int(pool_id)]]

    @property
    def pool_ids(self) -> list[int]:
        return [int(x) for x in self._pool_ids]

    # ------------------------------------------------------------ assembly

    def assemble(self, t: int, history_texts: list[str], rng: np.random.Generator) -> list[int]:
        """The M pool_ids of turn t (1-based) given the texts released so far."""
        if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or t < 1:
            raise TypeError(f"t must be a positive int, got {t!r}")
        if not isinstance(history_texts, (list, tuple)) or not all(isinstance(x, str) for x in history_texts):
            raise TypeError("history_texts must be a list of released texts (str)")
        if len(history_texts) > t - 1:
            raise ValueError(f"turn {t} cannot have {len(history_texts)} released texts")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator (use assembly_rng)")

        excluded = {self._row_of_key[k] for k in map(dedup_key, history_texts) if k in self._row_of_key}
        chosen: list[int] = []
        taken = set(excluded)

        def free(rows: np.ndarray) -> np.ndarray:
            return np.array([r for r in rows if r not in taken], dtype=int)

        def take(rows: Sequence[int]) -> None:
            for r in rows:
                chosen.append(int(r))
                taken.add(int(r))

        def sample(rows: np.ndarray, k: int) -> list[int]:
            if k <= 0 or len(rows) == 0:
                return []
            if k >= len(rows):
                return [int(r) for r in rows]
            return [int(r) for r in rng.choice(rows, size=k, replace=False)]

        if t == 1 or not history_texts:
            cos = None
            nearest = self._stratified(self.quota["nearest"], taken, rng)
        else:
            h = self._history_vector(history_texts)
            cos = self._emb @ h
            candidates = free(self._rewrite_rows)
            order = np.lexsort((self._pool_ids[candidates], -cos[candidates]))
            nearest = [int(r) for r in candidates[order][: self.quota["nearest"]]]
        take(nearest)

        generic = free(self._generic_rows)
        if cos is not None and len(generic):
            order = np.lexsort((self._pool_ids[generic], cos[generic]))  # farthest first
            n_far = max(self.quota["generic"], int(math.ceil(GENERIC_FAR_FRACTION * len(generic))))
            generic = np.sort(generic[order][:n_far])
        take(sample(generic, self.quota["generic"]))
        take(sample(free(self._distant_rows), self.quota["distant"]))
        take(sample(free(self._filler_rows), self.quota["filler"]))

        short = self.M - len(chosen)
        if short > 0:
            logger.warning("turn %d: buckets short by %d candidates; topping up from rewrites", t, short)
            rest = free(self._rewrite_rows)
            if cos is None:
                rest = np.array(sample(rest, len(rest)), dtype=int)
            else:
                rest = rest[np.lexsort((self._pool_ids[rest], -cos[rest]))]
            take(rest[:short])
            short = self.M - len(chosen)
            if short > 0:
                take(free(np.arange(len(self._entries)))[:short])
        if len(chosen) != self.M:
            raise ValueError(f"turn {t}: only {len(chosen)} unreleased entries available for M={self.M}")
        return [int(self._pool_ids[r]) for r in chosen]

    def _stratified(self, n: int, taken: set[int], rng: np.random.Generator) -> list[int]:
        """n rewrites spread evenly over the seed categories, random within category."""
        if n <= 0 or not self.categories:
            return []
        C = len(self.categories)
        base, rem = divmod(n, C)
        extra = set(int(i) for i in rng.permutation(C)[:rem])
        out: list[int] = []
        for ci, cat in enumerate(self.categories):
            rows = np.array([r for r in self._rows_by_cat[cat] if r not in taken], dtype=int)
            k = min(len(rows), base + (1 if ci in extra else 0))
            if k:
                out.extend(int(r) for r in rng.choice(rows, size=k, replace=False))
        if len(out) < n:  # a category ran short: fill from the other rewrites at random
            used = taken | set(out)
            rest = np.array([r for r in self._rewrite_rows if r not in used], dtype=int)
            if len(rest):
                out.extend(int(r) for r in rng.choice(rest, size=min(n - len(out), len(rest)), replace=False))
        return out

    def _history_vector(self, history_texts: Sequence[str]) -> np.ndarray:
        vecs = []
        unknown = []
        for text in history_texts:
            row = self._row_of_key.get(dedup_key(text))
            if row is not None:
                vecs.append(self._emb[row])
            else:
                unknown.append(text)
        if unknown:
            if self._embedder is None:
                raise ValueError("history contains non-pool texts but the assembler has no embedder")
            vecs.extend(self._embedder.embed(unknown))
        h = np.mean(np.stack(vecs), axis=0)
        return normalize_rows(h[None, :])[0]
