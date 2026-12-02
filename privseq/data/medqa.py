# MedQA-USMLE loader (Hugging Face `GBaker/MedQA-USMLE-4-options`).
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

from privseq.data.items import QAItem
from privseq.data.raw_cache import FetchFn, hf_fetch, load_raw_split
from privseq.io import sha256_hex

logger = logging.getLogger(__name__)

NAME = "medqa"
HF_REPO = "GBaker/MedQA-USMLE-4-options"
HF_CONFIG = None
SPLITS = ("train", "test")


def _normalize_options(raw_options: object) -> dict[str, str]:
    """Return options as {key: text}, sorted by key.

    Accepts the dict form used by this dataset and, defensively, a list of
    {'key': ..., 'value': ...} entries (the BigBio layout).
    """
    if isinstance(raw_options, dict):
        pairs = raw_options.items()
    elif isinstance(raw_options, list):
        pairs = [(o["key"], o["value"]) for o in raw_options]
    else:
        raise ValueError(f"Unsupported options format: {type(raw_options).__name__}")
    return {str(k).strip(): str(v).strip() for k, v in sorted(pairs) if v is not None}


def row_to_item(row: dict, split: str, index: int) -> QAItem:
    """Convert one raw MedQA row into a QAItem. Raises ValueError on a bad row."""
    options = _normalize_options(row["options"])
    gold_key = str(row["answer_idx"]).strip()
    if gold_key not in options:
        raise ValueError(f"answer_idx {gold_key!r} not among options {list(options)}")
    gold_text = options[gold_key]
    question = str(row["question"]).strip()
    meta: dict = {
        "split": split,
        "index": index,
        "meta_info": row.get("meta_info"),
        "question_sha": sha256_hex(question)[:16],
    }
    answer = row.get("answer")
    if answer is not None and str(answer).strip() != gold_text:
        meta["answer_mismatch"] = True
        meta["raw_answer"] = answer
    return QAItem(
        id=f"{NAME}-{split}-{index:05d}",
        question=question,
        options=options,
        gold_key=gold_key,
        gold_text=gold_text,
        source=NAME,
        meta=meta,
    )


def rows_to_items(rows: Iterable[dict], split: str) -> list[QAItem]:
    """Convert raw rows, skipping (and counting) rows that do not parse."""
    items: list[QAItem] = []
    skipped = 0
    mismatched = 0
    for index, row in enumerate(rows):
        try:
            item = row_to_item(row, split, index)
        except (KeyError, ValueError, TypeError) as exc:
            skipped += 1
            logger.warning("medqa/%s row %d skipped: %s", split, index, exc)
            continue
        mismatched += int(item.meta.get("answer_mismatch", False))
        items.append(item)
    if skipped or mismatched:
        logger.warning(
            "medqa/%s: %d rows skipped, %d rows where 'answer' differs from options[answer_idx]",
            split, skipped, mismatched,
        )
    return items


def load_medqa(
    data_dir: str | Path,
    splits: Iterable[str] = SPLITS,
    fetch: FetchFn | None = None,
) -> list[QAItem]:
    """Load MedQA as QAItems, using (and filling) the raw cache under data_dir."""
    fetch = fetch or hf_fetch(HF_REPO, HF_CONFIG)
    items: list[QAItem] = []
    for split in splits:
        rows = load_raw_split(data_dir, NAME, split, fetch)
        items.extend(rows_to_items(rows, split))
    logger.info("medqa: %d items from splits %s", len(items), list(splits))
    return items
