# Paired sessions (Appendix C.1).
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from privseq.data.items import QAItem
from privseq.io import iter_jsonl, write_jsonl_atomic

logger = logging.getLogger(__name__)

CALIBRATION = "calibration"
EVALUATION = "evaluation"


class InsufficientItemsError(RuntimeError):
    """A category has fewer items than sessions_per_category * T."""


@dataclass(frozen=True)
class Session:
    """One session: a fixed secret category and T private item ids in turn order."""

    session_id: int
    tuple_id: int
    split: str
    category_index: int
    category_name: str
    items: tuple[str, ...]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["items"] = list(self.items)
        return d

    @classmethod
    def from_dict(cls, row: Mapping) -> "Session":
        return cls(
            session_id=int(row["session_id"]),
            tuple_id=int(row["tuple_id"]),
            split=str(row["split"]),
            category_index=int(row["category_index"]),
            category_name=str(row["category_name"]),
            items=tuple(row["items"]),
        )


def scheme_categories(scheme_path: str | Path, label_field: str = "category") -> list[str]:
    """Category names in index order, taken from a label scheme file.

    'category' gives the labeler categories (the children of a hierarchical
    scheme); 'parent_category' gives the parents of a hierarchical scheme.
    """
    from privseq.data.labeling import LabelScheme  # local: avoids a module cycle at import time

    scheme = LabelScheme.from_yaml(scheme_path)
    if label_field == "parent_category":
        if not scheme.is_hierarchical:
            raise ValueError(f"{scheme_path}: label_field=parent_category needs a hierarchical scheme")
        return scheme.parents
    if label_field != "category":
        raise ValueError(f"label_field must be 'category' or 'parent_category', got {label_field!r}")
    return list(scheme.categories)


def group_by_category(items: Iterable[QAItem], label_field: str = "category") -> dict[str, list[QAItem]]:
    """Category name -> items carrying that label in meta[label_field]."""
    groups: dict[str, list[QAItem]] = defaultdict(list)
    for item in items:
        label = item.meta.get(label_field)
        if label is not None:
            groups[str(label)].append(item)
    return dict(groups)


def check_counts(
    counts: Mapping[str, int], categories: Sequence[str], sessions_per_category: int, T: int
) -> None:
    """Raise InsufficientItemsError listing every category's count if any is short."""
    need = sessions_per_category * T
    short = [c for c in categories if counts.get(c, 0) < need]
    if short:
        table = "\n".join(
            f"  {c:<24} {counts.get(c, 0):>6} available, need {need}"
            + ("   <-- SHORT" if c in short else "")
            for c in categories
        )
        max_n = min(counts.get(c, 0) for c in categories) // T
        raise InsufficientItemsError(
            f"Not enough prefiltered items for {sessions_per_category} sessions x T={T} per category "
            f"(short: {short}).\nPer-category counts:\n{table}\n"
            f"The largest feasible --sessions-per-category is {max_n}."
        )


def build_sessions(
    items_by_category: Mapping[str, Sequence[QAItem]],
    categories: Sequence[str],
    sessions_per_category: int,
    T: int,
    calibration_tuples: int,
    seed: int,
) -> list[Session]:
    """Build sessions_per_category tuples of K = len(categories) aligned sessions.

    Items of each category are sorted by id (so the result does not depend on
    the input order), permuted with a seeded rng and cut into consecutive
    blocks of T: block j is the session of tuple j.
    """
    if len(set(categories)) != len(categories) or len(categories) < 2:
        raise ValueError(f"Need at least two distinct categories, got {list(categories)}")
    if not 0 <= calibration_tuples < sessions_per_category:
        raise ValueError(
            f"calibration_tuples={calibration_tuples} must be in [0, sessions_per_category={sessions_per_category})"
        )
    counts = {c: len(items_by_category.get(c, ())) for c in categories}
    check_counts(counts, categories, sessions_per_category, T)

    rng = np.random.default_rng(seed)
    K = len(categories)
    blocks: list[list[list[str]]] = []
    for cat in categories:
        ids = sorted(it.id for it in items_by_category[cat])
        order = rng.permutation(len(ids))[: sessions_per_category * T]
        chosen = [ids[i] for i in order]
        blocks.append([chosen[j * T:(j + 1) * T] for j in range(sessions_per_category)])

    sessions: list[Session] = []
    for j in range(sessions_per_category):
        split = CALIBRATION if j < calibration_tuples else EVALUATION
        for k, cat in enumerate(categories):
            sessions.append(Session(
                session_id=j * K + k,
                tuple_id=j,
                split=split,
                category_index=k,
                category_name=cat,
                items=tuple(blocks[k][j]),
            ))
    all_ids = [i for s in sessions for i in s.items]
    assert len(all_ids) == len(set(all_ids)), "an item was used twice"
    logger.info(
        "Built %d tuples x K=%d (%d calibration, %d evaluation), T=%d, %d items",
        sessions_per_category, K, calibration_tuples, sessions_per_category - calibration_tuples, T, len(all_ids),
    )
    return sessions


def write_sessions(path: str | Path, sessions: Iterable[Session]) -> int:
    return write_jsonl_atomic(path, (s.to_dict() for s in sessions))


def read_sessions(path: str | Path) -> list[Session]:
    return [Session.from_dict(row) for row in iter_jsonl(path)]


class SessionTable:
    """Index over sessions: tuples, paired items, categories.

    Args:
        sessions: all sessions (every tuple must have K sessions with
            category_index 0..K-1 and the same number of turns).
    """

    def __init__(self, sessions: Sequence[Session]) -> None:
        if not sessions:
            raise ValueError("No sessions")
        self.sessions = list(sessions)
        self.by_id = {s.session_id: s for s in self.sessions}
        if len(self.by_id) != len(self.sessions):
            raise ValueError("Duplicate session ids")
        names: dict[int, str] = {}
        for s in self.sessions:
            if names.setdefault(s.category_index, s.category_name) != s.category_name:
                raise ValueError(f"category_index {s.category_index} has two names")
        self.K = len(names)
        if sorted(names) != list(range(self.K)):
            raise ValueError(f"category indices must be 0..K-1, got {sorted(names)}")
        self.category_names = [names[k] for k in range(self.K)]
        self.tuples: dict[int, list[Session]] = {}
        for s in sorted(self.sessions, key=lambda x: (x.tuple_id, x.category_index)):
            self.tuples.setdefault(s.tuple_id, []).append(s)
        lengths = {len(s.items) for s in self.sessions}
        if len(lengths) != 1:
            raise ValueError(f"Sessions have different numbers of turns: {sorted(lengths)}")
        self.T = lengths.pop()
        for tid, group in self.tuples.items():
            if [s.category_index for s in group] != list(range(self.K)):
                raise ValueError(f"Tuple {tid} does not have one session per category")

    @classmethod
    def from_file(cls, path: str | Path) -> "SessionTable":
        return cls(read_sessions(path))

    def tuple_ids(self, split: str | None = None) -> list[int]:
        """Sorted tuple ids, optionally only those of one split."""
        return sorted(t for t, group in self.tuples.items() if split is None or group[0].split == split)

    def paired_item(self, tuple_id: int, category_index: int, t: int) -> str:
        """Item id q_{s,t} of tuple `tuple_id` (t is 1-based)."""
        if not 1 <= t <= self.T:
            raise ValueError(f"turn t={t} outside 1..{self.T}")
        return self.tuples[tuple_id][category_index].items[t - 1]

    def paired_items(self, tuple_id: int, t: int) -> list[str]:
        """The K item ids q_{0..K-1,t} of a tuple at turn t (1-based)."""
        return [self.paired_item(tuple_id, k, t) for k in range(self.K)]

    def all_item_ids(self) -> set[str]:
        return {i for s in self.sessions for i in s.items}
