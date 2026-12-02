# The common question-answer record used by every domain, plus JSONL helpers.
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from privseq.io import iter_jsonl, write_jsonl_atomic


@dataclass
class QAItem:
    """One multiple-choice question.

    Attributes:
        id: stable identifier, unique within a dataset (e.g. 'medqa-train-00042').
        question: the question text shown to the model (the user's prompt).
        options: option key -> option text, e.g. {'A': '...', 'B': '...'}.
        gold_key: key of the correct option (must be in `options`).
        gold_text: text of the correct option.
        source: dataset name, 'medqa' or 'casehold'.
        meta: free-form extra fields (split, original label, category labels, ...).
    """

    id: str
    question: str
    options: dict[str, str]
    gold_key: str
    gold_text: str
    source: str
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.gold_key not in self.options:
            raise ValueError(f"{self.id}: gold_key {self.gold_key!r} not in options {list(self.options)}")

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form for JSON serialisation."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "QAItem":
        """Inverse of to_dict()."""
        return cls(
            id=str(row["id"]),
            question=row["question"],
            options=dict(row["options"]),
            gold_key=row["gold_key"],
            gold_text=row["gold_text"],
            source=row["source"],
            meta=dict(row.get("meta") or {}),
        )


def write_items(path: str | Path, items: Iterable[QAItem]) -> int:
    """Write QAItems to a JSONL file atomically. Returns the number written."""
    return write_jsonl_atomic(path, (item.to_dict() for item in items))


def read_items(path: str | Path) -> list[QAItem]:
    """Read QAItems from a JSONL file written by write_items()."""
    return [QAItem.from_dict(row) for row in iter_jsonl(path)]
