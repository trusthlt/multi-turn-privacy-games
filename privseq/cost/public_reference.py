# Public-reference cost tables (Appendix C.2).
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from privseq.data.items import QAItem
from privseq.io import iter_jsonl, sha256_hex, write_jsonl_atomic
from privseq.llm.client import LLMClient
from privseq.llm.embed import Embedder, normalize_rows
from privseq.pool.build import seed_question_text
from privseq.pool.cache_answers import EXTERNAL_PARAMS, external_answers

logger = logging.getLogger(__name__)


def select_reference_items(
    labeled_items: Sequence[QAItem],
    categories: Sequence[str],
    excluded_ids: set[str],
    per_category: int,
    seed: int,
    label_field: str = "category",
    splits: Sequence[str] = ("train",),
) -> list[tuple[int, QAItem]]:
    """(category_index, item) pairs: `per_category` items per category, none in `excluded_ids`."""
    rng = np.random.default_rng(seed)
    split_set = set(splits)
    out: list[tuple[int, QAItem]] = []
    counts = {}
    for k, cat in enumerate(categories):
        pool = sorted(
            (it for it in labeled_items
             if it.meta.get(label_field) == cat and it.id not in excluded_ids
             and (not split_set or it.meta.get("split") in split_set)),
            key=lambda it: it.id,
        )
        counts[cat] = len(pool)
        if len(pool) < per_category:
            raise RuntimeError(
                f"Not enough reference items for {cat!r}: {len(pool)} < {per_category}. Counts so far: {counts}"
            )
        for i in sorted(rng.choice(len(pool), size=per_category, replace=False)):
            out.append((k, pool[int(i)]))
    return out


def answer_reference_items(
    refs: Sequence[tuple[int, QAItem]],
    categories: Sequence[str],
    client: LLMClient,
    items_path: str | Path,
    answers_path: str | Path,
    casehold_words: int = 60,
) -> list[list[str]]:
    """Answer each reference item with the external LLM; write both files. Returns answers per category."""
    texts = [seed_question_text(item, casehold_words) for _, item in refs]
    answers = external_answers(texts, client, EXTERNAL_PARAMS)
    write_jsonl_atomic(items_path, (
        {"item_id": item.id, "category_index": k, "category": categories[k], "text": text}
        for (k, item), text in zip(refs, texts)
    ))
    write_jsonl_atomic(answers_path, (
        {"item_id": item.id, "category_index": k, "text_sha": sha256_hex(text), "answer": answer}
        for (k, item), text, answer in zip(refs, texts, answers)
    ))
    by_cat: list[list[str]] = [[] for _ in categories]
    for (k, _), answer in zip(refs, answers):
        by_cat[k].append(answer)
    return by_cat


def load_reference_answers(path: str | Path, K: int) -> list[list[str]]:
    """Reference answers grouped by category index (from reference/answers.jsonl)."""
    by_cat: list[list[str]] = [[] for _ in range(K)]
    for row in iter_jsonl(path):
        by_cat[int(row["category_index"])].append(row["answer"])
    if any(not a for a in by_cat):
        raise ValueError(f"{path}: some category has no reference answers")
    return by_cat


def q_pub_raw_matrix(pool_answer_emb: np.ndarray, ref_answer_emb: Sequence[np.ndarray]) -> np.ndarray:
    """(P, K) raw Q_pub: mean over r of cos01 between pool answers and category-s reference answers."""
    a = normalize_rows(pool_answer_emb)
    cols = []
    for refs in ref_answer_emb:
        r = normalize_rows(refs)
        cols.append(((a @ r.T) + 1.0).mean(axis=1) / 2.0)
    return np.stack(cols, axis=1).astype(np.float64)


def rescale(q_raw: np.ndarray) -> np.ndarray:
    """Min-max rescale a table to [0, 1]; a constant table becomes all zeros (logged)."""
    lo, hi = float(q_raw.min()), float(q_raw.max())
    if hi - lo <= 1e-12:
        logger.warning("public-reference table is constant (%.6f); rescaled Q set to 0", lo)
        return np.zeros_like(q_raw)
    return (q_raw - lo) / (hi - lo)


class PublicReferenceCostBuilder:
    """`cost_builder(pool_ids, tuple_id, t) -> (M, K)` with c = 1 - rescaled Q_pub.

    Args:
        q_raw: pool_id -> length-K vector of raw Q_pub values.
    """

    def __init__(self, q_raw: Mapping[int, np.ndarray]) -> None:
        self._q_raw = {int(k): np.asarray(v, dtype=np.float64) for k, v in q_raw.items()}
        widths = {v.shape for v in self._q_raw.values()}
        if len(widths) != 1:
            raise ValueError(f"inconsistent Q_pub rows: {widths}")
        self.K = widths.pop()[0]
        self.raw_log: list[dict] = []

    @classmethod
    def from_answers(
        cls,
        pool_answers: Mapping[int, str],
        reference_answers: Sequence[Sequence[str]],
        embedder: Embedder,
    ) -> "PublicReferenceCostBuilder":
        """Embed pool answers and reference answers (cached embedder) and build the raw table."""
        pool_ids = sorted(pool_answers)
        a = embedder.embed([pool_answers[p] for p in pool_ids])
        refs = [embedder.embed(list(r)) for r in reference_answers]
        q = q_pub_raw_matrix(a, refs)
        return cls({p: q[i] for i, p in enumerate(pool_ids)})

    @classmethod
    def from_npz(cls, path: str | Path) -> "PublicReferenceCostBuilder":
        with np.load(path, allow_pickle=False) as data:
            return cls({int(p): row for p, row in zip(data["pool_ids"], data["q"])})

    def save_npz(self, path: str | Path, categories: Sequence[str]) -> None:
        import os

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ids = sorted(self._q_raw)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, pool_ids=np.array(ids), q=np.stack([self._q_raw[i] for i in ids]),
                 categories=np.array(list(categories)))
        os.replace(tmp, path)

    def raw_q(self, pool_ids: Sequence[int]) -> np.ndarray:
        """(M, K) raw (not rescaled) Q_pub values."""
        return np.stack([self._q_raw[int(p)] for p in pool_ids])

    def q_table(self, pool_ids: Sequence[int], tuple_id: int | None = None, t: int | None = None) -> np.ndarray:
        raw = self.raw_q(pool_ids)
        self.raw_log.append({
            "tuple_id": tuple_id, "t": t,
            "raw_min": float(raw.min()), "raw_max": float(raw.max()), "raw_mean": float(raw.mean()),
        })
        logger.debug("public_reference raw Q (tuple %s, t %s): min %.4f max %.4f", tuple_id, t, raw.min(), raw.max())
        return rescale(raw)

    def __call__(self, pool_ids: Sequence[int], tuple_id: int, t: int) -> np.ndarray:
        return 1.0 - self.q_table(pool_ids, tuple_id, t)
