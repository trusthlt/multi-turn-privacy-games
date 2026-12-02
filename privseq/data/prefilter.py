# Prefilter (Appendix C.1).
from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from privseq.data.items import QAItem, write_items
from privseq.data.mcq import format_options, parse_letter
from privseq.io import iter_jsonl, write_jsonl_atomic, write_text_atomic
from privseq.llm.client import LLMClient, SamplingParams

logger = logging.getLogger(__name__)

# Prefilter prompt.
PREFILTER_TEMPLATE = (
    "Answer the following multiple-choice question. Reply with the letter of the correct option only.\n"
    "Question: {stem}\n"
    "Options:\n"
    "{options}\n"
    "Answer:"
)

# Greedy decoding. 32 new tokens is enough for a letter
# and leaves room for a short preamble that parse_letter() skips.
PREFILTER_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=32)


def build_prefilter_prompt(item: QAItem) -> str:
    """The prefilter prompt for one item (sent as a single user message)."""
    return PREFILTER_TEMPLATE.format(stem=item.question, options=format_options(item.options))


@dataclass
class PrefilterResult:
    """Output of prefilter_items().

    kept: items answered correctly (unchanged copies).
    records: one row per input item: item_id, category, external_answer (raw
        reply), parsed (letter or None), gold_key, correct.
    summary: counts overall and per category.
    """

    kept: list[QAItem]
    records: list[dict]
    summary: dict


def prefilter_items(
    items: Sequence[QAItem],
    client: LLMClient,
    params: SamplingParams = PREFILTER_PARAMS,
    label_field: str = "category",
) -> PrefilterResult:
    """Ask the external LLM every item and keep the correctly answered ones."""
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Item ids must be unique")
    replies = client.generate([build_prefilter_prompt(it) for it in items], params)
    kept: list[QAItem] = []
    records: list[dict] = []
    for item, reply in zip(items, replies):
        letter = parse_letter(reply)
        correct = letter == item.gold_key
        records.append({
            "item_id": item.id,
            "category": item.meta.get(label_field),
            "external_answer": reply,
            "parsed": letter,
            "gold_key": item.gold_key,
            "correct": correct,
        })
        if correct:
            kept.append(item)

    per_cat_total = Counter(r["category"] for r in records)
    per_cat_kept = Counter(r["category"] for r in records if r["correct"])
    summary = {
        "external_model": client.model_name,
        "n_items": len(items),
        "n_kept": len(kept),
        "accuracy": len(kept) / len(items) if items else 0.0,
        "n_unparsed": sum(1 for r in records if r["parsed"] is None),
        "per_category": {
            str(c): {"total": per_cat_total[c], "kept": per_cat_kept[c]} for c in sorted(per_cat_total, key=str)
        },
    }
    logger.info(
        "Prefilter: kept %d/%d items (accuracy %.3f, %d unparsed)",
        summary["n_kept"], summary["n_items"], summary["accuracy"], summary["n_unparsed"],
    )
    for cat, counts in summary["per_category"].items():
        logger.info("  %s: kept %d/%d", cat, counts["kept"], counts["total"])
    return PrefilterResult(kept=kept, records=records, summary=summary)


def write_prefilter_outputs(
    result: PrefilterResult, items_path: Path, answers_path: Path, summary_path: Path
) -> None:
    """Write kept items, all answer records and the summary (atomically)."""
    write_items(items_path, result.kept)
    write_jsonl_atomic(answers_path, result.records)
    write_text_atomic(summary_path, json.dumps(result.summary, indent=2, ensure_ascii=False))


def load_prefilter_answers(path: str | Path) -> dict[str, str]:
    """item_id -> raw external answer, from prefilter/answers.jsonl."""
    return {row["item_id"]: row["external_answer"] for row in iter_jsonl(path)}
