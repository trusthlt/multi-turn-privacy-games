# Download-once cache for raw Hugging Face dataset splits.
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Iterable

from privseq.io import read_jsonl, write_jsonl_atomic

logger = logging.getLogger(__name__)

# A fetch function takes a split name and returns an iterable of raw row dicts.
FetchFn = Callable[[str], Iterable[dict]]


def raw_split_path(data_dir: str | Path, name: str, split: str) -> Path:
    """Location of the cached raw JSONL for one split."""
    return Path(data_dir) / "raw" / name / f"{split}.jsonl"


def hf_fetch(repo: str, config: str | None = None) -> FetchFn:
    """Return a fetch function that downloads a split from the Hugging Face Hub.

    It first tries ``datasets.load_dataset(repo, config, split=...)``. If that
    fails (for example because the repo uses a loading script, which recent
    `datasets` versions refuse to run), it falls back to the Hub's automatic
    parquet conversion on the ``refs/convert/parquet`` branch.
    """

    def fetch(split: str) -> Iterable[dict]:
        import datasets  # imported lazily: heavy, and not needed when the cache exists

        try:
            ds = datasets.load_dataset(repo, config, split=split)
        except Exception as exc:  # noqa: BLE001 - any failure triggers the parquet fallback
            logger.warning("load_dataset(%s, %s) failed (%s); trying parquet branch", repo, config, exc)
            pattern = (
                f"hf://datasets/{repo}@refs%2Fconvert%2Fparquet/"
                f"{config or 'default'}/{split}/*.parquet"
            )
            ds = datasets.load_dataset("parquet", data_files={split: pattern}, split=split)
        for row in ds:
            yield dict(row)

    return fetch


def load_raw_split(data_dir: str | Path, name: str, split: str, fetch: FetchFn) -> list[dict]:
    """Return the raw rows of one split, downloading and caching them if needed."""
    path = raw_split_path(data_dir, name, split)
    if path.exists():
        rows = read_jsonl(path)
        logger.info("Loaded %d cached raw rows from %s", len(rows), path)
        return rows
    logger.info("Raw cache miss for %s/%s; fetching", name, split)
    rows = [dict(r) for r in fetch(split)]
    write_jsonl_atomic(path, rows)
    logger.info("Cached %d raw rows to %s", len(rows), path)
    return rows
