# Domain name -> loader dispatch, and standard locations of processed files.
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from privseq.data import casehold, medqa
from privseq.data.items import QAItem
from privseq.data.raw_cache import FetchFn

DEFAULT_SPLITS = {"medqa": medqa.SPLITS, "casehold": casehold.SPLITS}


def load_domain(
    domain: str,
    data_dir: str | Path,
    splits: Iterable[str] | None = None,
    fetch: FetchFn | None = None,
) -> list[QAItem]:
    """Load all requested splits of a domain ('medqa' or 'casehold') as QAItems."""
    if domain == "medqa":
        return medqa.load_medqa(data_dir, splits or medqa.SPLITS, fetch)
    if domain == "casehold":
        return casehold.load_casehold(data_dir, splits or casehold.SPLITS, fetch)
    raise ValueError(f"Unknown domain {domain!r}; expected 'medqa' or 'casehold'")


def processed_items_path(data_dir: str | Path, domain: str) -> Path:
    """Where scripts/01_download_data.py writes the QAItems of a domain."""
    return Path(data_dir) / "processed" / f"{domain}_items.jsonl"
