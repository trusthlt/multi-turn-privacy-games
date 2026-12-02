# CaseHOLD loader (Hugging Face `casehold/casehold`, config 'all').
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

from privseq.data.items import QAItem
from privseq.data.raw_cache import FetchFn, hf_fetch, load_raw_split
from privseq.io import sha256_hex

logger = logging.getLogger(__name__)

NAME = "casehold"
HF_REPO = "casehold/casehold"
HF_CONFIG = "all"
SPLITS = ("train", "validation", "test")
NUM_HOLDINGS = 5
OPTION_KEYS = ("A", "B", "C", "D", "E")
HOLDING_PLACEHOLDER = "<HOLDING>"


def row_to_item(row: dict, split: str, index: int) -> QAItem:
    """Convert one raw CaseHOLD row into a QAItem. Raises ValueError on a bad row."""
    label = int(str(row["label"]).strip())
    if not 0 <= label < NUM_HOLDINGS:
        raise ValueError(f"label {label} out of range 0..{NUM_HOLDINGS - 1}")
    options = {OPTION_KEYS[i]: str(row[f"holding_{i}"]).strip() for i in range(NUM_HOLDINGS)}
    gold_key = OPTION_KEYS[label]
    question = str(row["citing_prompt"]).strip()
    meta = {
        "split": split,
        "index": index,
        "example_id": row.get("example_id"),
        "label": label,
        "has_holding_placeholder": HOLDING_PLACEHOLDER in question,
        "question_sha": sha256_hex(question)[:16],
    }
    return QAItem(
        id=f"{NAME}-{split}-{index:06d}",
        question=question,
        options=options,
        gold_key=gold_key,
        gold_text=options[gold_key],
        source=NAME,
        meta=meta,
    )


def rows_to_items(rows: Iterable[dict], split: str) -> list[QAItem]:
    """Convert raw rows, skipping (and counting) rows that do not parse."""
    items: list[QAItem] = []
    skipped = 0
    for index, row in enumerate(rows):
        try:
            items.append(row_to_item(row, split, index))
        except (KeyError, ValueError, TypeError) as exc:
            skipped += 1
            logger.warning("casehold/%s row %d skipped: %s", split, index, exc)
    if skipped:
        logger.warning("casehold/%s: %d rows skipped", split, skipped)
    return items


def load_casehold(
    data_dir: str | Path,
    splits: Iterable[str] = SPLITS,
    fetch: FetchFn | None = None,
) -> list[QAItem]:
    """Load CaseHOLD as QAItems, using (and filling) the raw cache under data_dir."""
    fetch = fetch or hf_fetch(HF_REPO, HF_CONFIG)
    items: list[QAItem] = []
    for split in splits:
        rows = load_raw_split(data_dir, NAME, split, fetch)
        items.extend(rows_to_items(rows, split))
    logger.info("casehold: %d items from splits %s", len(items), list(splits))
    return items
