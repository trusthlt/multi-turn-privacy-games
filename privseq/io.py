# Small file helpers shared across the package: JSONL reading/writing and hashing.
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

logger = logging.getLogger(__name__)


def sha256_hex(text: str) -> str:
    """Return the hex sha256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    """Serialise `obj` to JSON with sorted keys and no extra whitespace.

    Used whenever a hash must be stable across runs and machines.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def safe_name(name: str) -> str:
    """Turn a model id like 'Qwen/Qwen2.5-7B-Instruct' into a file-name-safe string."""
    return re.sub(r"[^A-Za-z0-9._-]+", "__", name).strip("_") or "unnamed"


def iter_jsonl(path: str | Path, skip_bad_lines: bool = False) -> Iterator[dict]:
    """Yield one dict per line of a JSONL file.

    Args:
        path: file to read.
        skip_bad_lines: if True, lines that are not valid JSON (for example a last
            line truncated by a crash) are logged and skipped instead of raising.
    """
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if not skip_bad_lines:
                    raise
                logger.warning("Skipping malformed JSON line %d in %s", lineno, path)


def read_jsonl(path: str | Path, skip_bad_lines: bool = False) -> list[dict]:
    """Read a whole JSONL file into a list of dicts."""
    return list(iter_jsonl(path, skip_bad_lines=skip_bad_lines))


def write_jsonl_atomic(path: str | Path, rows: Iterable[dict]) -> int:
    """Write rows to `path` as JSONL via a temp file and rename. Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return count


def append_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Append rows to a JSONL file (created if missing) and fsync. Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
        fh.flush()
        os.fsync(fh.fileno())
    return count


def write_text_atomic(path: str | Path, text: str) -> None:
    """Write a text file via a temp file and rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
