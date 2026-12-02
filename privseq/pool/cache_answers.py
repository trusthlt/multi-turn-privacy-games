# Cached external answers to pool entries.
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from privseq.io import iter_jsonl, sha256_hex, write_jsonl_atomic
from privseq.llm.client import LLMClient, SamplingParams
from privseq.pool.build import PoolEntry

logger = logging.getLogger(__name__)

EXTERNAL_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=256)


def external_answers(texts: Sequence[str], client: LLMClient, params: SamplingParams = EXTERNAL_PARAMS) -> list[str]:
    """The external LLM's answer to each text (text alone as the user message)."""
    return client.generate(list(texts), params)


def cache_pool_answers(
    entries: Sequence[PoolEntry],
    client: LLMClient,
    out_path: str | Path,
    params: SamplingParams = EXTERNAL_PARAMS,
) -> dict[int, str]:
    """Answer every pool entry and write pool/answers.jsonl. Returns pool_id -> answer."""
    answers = external_answers([e.text for e in entries], client, params)
    rows = [
        {"pool_id": e.pool_id, "text_sha": sha256_hex(e.text), "answer": a}
        for e, a in zip(entries, answers)
    ]
    write_jsonl_atomic(out_path, rows)
    logger.info("Wrote %d pool answers to %s", len(rows), out_path)
    return {e.pool_id: a for e, a in zip(entries, answers)}


def load_pool_answers(path: str | Path, entries: Sequence[PoolEntry] | None = None) -> dict[int, str]:
    """pool_id -> cached answer. With `entries`, check that each answer belongs to the same text."""
    rows = list(iter_jsonl(path))
    answers = {int(r["pool_id"]): r["answer"] for r in rows}
    if entries is not None:
        shas = {int(r["pool_id"]): r.get("text_sha") for r in rows}
        stale = [e.pool_id for e in entries if e.pool_id in shas and shas[e.pool_id] != sha256_hex(e.text)]
        if stale:
            raise ValueError(f"{path}: answers for pool ids {stale[:10]} belong to other texts (pool rebuilt?)")
        missing = [e.pool_id for e in entries if e.pool_id not in answers]
        if missing:
            raise KeyError(f"{path}: no cached answer for {len(missing)} pool entries, e.g. {missing[:10]}")
    return answers


# ------------------------------------------------- answers to released texts (05b)

RELEASED_ANSWERS_FILE = "external_answers.jsonl"


def released_answers_path(run_dir: str | Path) -> Path:
    """`<run_dir>/external_answers.jsonl`: external answers to the released texts of redaction / paraphrase."""
    return Path(run_dir) / RELEASED_ANSWERS_FILE


def load_text_answers(path: str | Path) -> dict[str, str]:
    """text sha256 -> external answer ({} when the file does not exist)."""
    path = Path(path)
    if not path.exists():
        return {}
    return {r["text_sha"]: r["answer"] for r in iter_jsonl(path)}


def cache_text_answers(
    texts: Sequence[str],
    client: LLMClient,
    out_path: str | Path,
    params: SamplingParams = EXTERNAL_PARAMS,
) -> tuple[dict[str, str], int]:
    """External answer to every distinct text (prompt = the text alone, as for pool entries).

    Rows {text_sha, text, answer} already in `out_path` are kept and not asked again;
    the new ones are added and the file is rewritten atomically. Returns
    (text sha -> answer for every row, number of new texts answered).
    """
    out_path = Path(out_path)
    rows: dict[str, dict] = {}
    if out_path.exists():
        rows = {r["text_sha"]: r for r in iter_jsonl(out_path)}
    distinct: dict[str, str] = {}
    for text in texts:
        distinct.setdefault(sha256_hex(text), text)
    todo = [(sha, text) for sha, text in distinct.items() if sha not in rows]
    if todo:
        answers = external_answers([t for _, t in todo], client, params)
        for (sha, text), answer in zip(todo, answers):
            rows[sha] = {"text_sha": sha, "text": text, "answer": answer}
    write_jsonl_atomic(out_path, sorted(rows.values(), key=lambda r: r["text_sha"]))
    logger.info("%s: %d distinct texts, %d new, %d rows", out_path, len(distinct), len(todo), len(rows))
    return {sha: r["answer"] for sha, r in rows.items()}, len(todo)
