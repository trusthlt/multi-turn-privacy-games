# Two-labeler agreement labeling of QAItems into secret categories.
from __future__ import annotations

import csv
import json
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import yaml

from privseq.data.items import QAItem, write_items
from privseq.io import write_text_atomic
from privseq.llm.client import LLMClient, Message, SamplingParams

logger = logging.getLogger(__name__)

LABELED_ITEMS_FILE = "qa_items_labeled.jsonl"
AUDIT_FILE = "qa_items_labeled_audit.csv"
SUMMARY_FILE = "labeling_summary.json"

# Greedy, short outputs: the answer is a single category name.
DEFAULT_LABEL_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=32)

# How each source is described in the prompt.
SOURCE_DESCRIPTIONS = {
    "medqa": "medical exam question",
    "casehold": "excerpt from a legal case",
}

AUDIT_COLUMNS = [
    "id", "source", "labeler_a", "labeler_b", "raw_a", "raw_b",
    "label_a", "label_b", "parent_a", "parent_b", "agree", "agree_parent",
]

OTHER_LABEL = "other"  # explicit none-of-the-above class offered to the labelers
_PREFIX_RE = re.compile(r"^(?:the\s+)?(?:final\s+)?(?:label|category|answer|specialty|class)(?:\s+is)?\s*[:\-]?\s*")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def normalize_label(text: str) -> str:
    """Lowercase, turn '_', '-' and '/' into spaces, drop other punctuation, collapse spaces."""
    text = text.lower()
    text = re.sub(r"[_\-/]+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class LabelScheme:
    """The label set given to the labelers.

    Attributes:
        categories: labels the LLMs choose from (the children, if hierarchical).
        parent_of: child -> parent, or None for a flat scheme.
        synonyms: synonym -> canonical category (an entry of `categories`).
    """

    categories: list[str]
    parent_of: dict[str, str] | None = None
    synonyms: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.categories) < 2:
            raise ValueError("A label scheme needs at least two categories")
        self._lookup: dict[str, str] = {}
        for cat in self.categories:
            norm = normalize_label(cat)
            if not norm:
                raise ValueError(f"Category {cat!r} is empty after normalisation")
            if norm in self._lookup:
                raise ValueError(f"Categories {self._lookup[norm]!r} and {cat!r} collide after normalisation")
            self._lookup[norm] = cat
        for syn, target in self.synonyms.items():
            if target not in self.categories:
                raise ValueError(f"Synonym {syn!r} maps to unknown category {target!r}")
            norm = normalize_label(syn)
            existing = self._lookup.get(norm)
            if existing is not None and existing != target:
                raise ValueError(f"Synonym {syn!r} collides with category {existing!r}")
            self._lookup[norm] = target
        if self.parent_of is not None:
            missing = [c for c in self.categories if c not in self.parent_of]
            if missing:
                raise ValueError(f"Categories without a parent: {missing}")

    @classmethod
    def flat(cls, categories: Sequence[str], synonyms: dict[str, str] | None = None) -> "LabelScheme":
        return cls(categories=list(categories), parent_of=None, synonyms=dict(synonyms or {}))

    @classmethod
    def hierarchical(
        cls, tree: dict[str, Sequence[str]], synonyms: dict[str, str] | None = None
    ) -> "LabelScheme":
        """Build from {parent: [children]}. Each child must appear under exactly one parent."""
        parent_of: dict[str, str] = {}
        children: list[str] = []
        for parent, kids in tree.items():
            if not kids:
                raise ValueError(f"Parent {parent!r} has no children")
            for kid in kids:
                if kid in parent_of:
                    raise ValueError(f"Child {kid!r} appears under {parent_of[kid]!r} and {parent!r}")
                parent_of[kid] = parent
                children.append(kid)
        return cls(categories=children, parent_of=parent_of, synonyms=dict(synonyms or {}))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LabelScheme":
        """Load a scheme file with either 'categories' or 'hierarchy', plus optional 'synonyms'."""
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        # forbidden_terms is read by privseq.pool.build (pool vocabulary filter).
        # parent_synonyms (synonym -> parent) is read by privseq.eval.text_adversary.adversary_synonyms.
        allowed = {"categories", "hierarchy", "synonyms", "parent_synonyms", "description", "forbidden_terms"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        if ("categories" in raw) == ("hierarchy" in raw):
            raise ValueError(f"{path}: give exactly one of 'categories' or 'hierarchy'")
        synonyms = raw.get("synonyms") or {}
        if "hierarchy" in raw:
            return cls.hierarchical(raw["hierarchy"], synonyms)
        return cls.flat(raw["categories"], synonyms)

    @property
    def is_hierarchical(self) -> bool:
        return self.parent_of is not None

    @property
    def parents(self) -> list[str]:
        """Distinct parents in first-seen order (empty for a flat scheme)."""
        if self.parent_of is None:
            return []
        return list(dict.fromkeys(self.parent_of[c] for c in self.categories))

    def parent(self, label: str | None) -> str | None:
        """Parent of a child label (None for flat schemes or a None label)."""
        if label is None or self.parent_of is None:
            return None
        return self.parent_of[label]

    def lookup(self, text: str) -> str | None:
        """Exact (normalised) match of a category name or synonym."""
        return self._lookup.get(normalize_label(text))

    def find_mentions(self, text: str) -> set[str]:
        """Canonical categories whose name or synonym appears as whole words in `text`."""
        norm = f" {normalize_label(text)} "
        return {cat for key, cat in self._lookup.items() if f" {key} " in norm}


def parse_label(raw: str | None, scheme: LabelScheme) -> str | None:
    """Map a raw LLM output to a category, or None if it cannot be decided.

    Steps: drop <think>...</think> blocks; try the whole output and its first
    non-empty line as an exact name or synonym (after removing prefixes such
    as 'Label:'); otherwise accept the output only if exactly one category is
    mentioned in it.
    """
    if not raw:
        return None
    text = _THINK_RE.sub(" ", raw).strip()
    if not text:
        return None
    lines = [ln for ln in text.splitlines() if ln.strip()]
    candidates = [text] + ([lines[0]] if lines else [])
    for cand in candidates:
        norm = normalize_label(cand)
        for option in (norm, _PREFIX_RE.sub("", norm)):
            if option == OTHER_LABEL:
                return OTHER_LABEL
            label = scheme.lookup(option)
            if label is not None:
                return label
    mentions = scheme.find_mentions(text)
    if len(mentions) == 1:
        return next(iter(mentions))
    return None


def build_prompt(
    item: QAItem, scheme: LabelScheme, include_options: bool = False, offer_other: bool = True
) -> list[Message]:
    """Chat prompt asking for exactly one category name and nothing else.

    With `offer_other` the list ends with an explicit `other` class
    for items that fit none of the categories. Items labeled `other` by either
    labeler are dropped by label_items().
    """
    subject = SOURCE_DESCRIPTIONS.get(item.source, "text")
    category_lines = "\n".join(f"- {c}" for c in scheme.categories)
    if offer_other:
        category_lines += f"\n- {OTHER_LABEL} (none of the categories above fits)"
    parts = [
        f"Classify the following {subject} into exactly one of these categories:",
        category_lines,
        "",
        "Text:",
        item.question,
    ]
    if include_options:
        parts += ["", "Answer options:"] + [f"{k}. {v}" for k, v in item.options.items()]
    parts += [
        "",
        "Reply with exactly one category name from the list, written exactly as in the list. "
        "Output the label only, with no explanation.",
    ]
    return [
        {"role": "system", "content": "You are a careful annotator. You answer with a single label."},
        {"role": "user", "content": "\n".join(parts)},
    ]


@dataclass
class LabelingResult:
    """Output of label_items()."""

    kept: list[QAItem]
    audit_rows: list[dict]
    summary: dict


def label_items(
    items: Sequence[QAItem],
    scheme: LabelScheme,
    clients: Sequence[LLMClient],
    params: SamplingParams = DEFAULT_LABEL_PARAMS,
    include_options: bool = False,
    release_backends: bool = True,
    offer_other: bool = True,
) -> LabelingResult:
    """Label items with two LLM clients and keep those where both agree.

    Args:
        items: items to label.
        scheme: label set (flat or hierarchical).
        clients: exactly two clients for two different models. They run one
            after the other, so only one model needs to be in GPU memory.
        params: sampling settings (greedy by default).
        include_options: also show the answer options in the prompt.
        release_backends: call client.close() after each labeler finishes, to
            free GPU memory before the next model loads.

    Returns:
        LabelingResult. Kept items are copies whose meta has 'category',
        'labelers' and, for hierarchical schemes, 'parent_category'.
    """
    if len(clients) != 2:
        raise ValueError(f"Expected exactly two labeler clients, got {len(clients)}")
    name_a, name_b = clients[0].model_name, clients[1].model_name
    if name_a == name_b:
        raise ValueError(f"The two labelers must be different models, both are {name_a!r}")
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Item ids must be unique")

    prompts = [build_prompt(it, scheme, include_options, offer_other) for it in items]
    raw_outputs: list[list[str]] = []
    for client in clients:
        logger.info("Labeling %d items with %s", len(items), client.model_name)
        raw_outputs.append(client.generate(prompts, params))
        if release_backends:
            client.close()

    kept: list[QAItem] = []
    audit_rows: list[dict] = []
    for item, raw_a, raw_b in zip(items, raw_outputs[0], raw_outputs[1]):
        label_a = parse_label(raw_a, scheme)
        label_b = parse_label(raw_b, scheme)
        is_other = OTHER_LABEL in (label_a, label_b)
        if is_other:
            # An `other` verdict from either labeler drops the item.
            parent_a = parent_b = None
        else:
            parent_a, parent_b = scheme.parent(label_a), scheme.parent(label_b)
        agree = (not is_other) and label_a is not None and label_a == label_b
        agree_parent = scheme.is_hierarchical and parent_a is not None and parent_a == parent_b
        audit_rows.append({
            "id": item.id, "source": item.source,
            "labeler_a": name_a, "labeler_b": name_b,
            "raw_a": raw_a, "raw_b": raw_b,
            "label_a": label_a or "", "label_b": label_b or "",
            "parent_a": parent_a or "", "parent_b": parent_b or "",
            "agree": agree, "agree_parent": agree_parent,
        })
        if agree:
            meta = dict(item.meta)
            meta["category"] = label_a
            meta["labelers"] = [name_a, name_b]
            if scheme.is_hierarchical:
                meta["parent_category"] = parent_a
            kept.append(QAItem(
                id=item.id, question=item.question, options=dict(item.options),
                gold_key=item.gold_key, gold_text=item.gold_text, source=item.source, meta=meta,
            ))

    summary = _summarize(items, kept, audit_rows, scheme, name_a, name_b)
    logger.info(
        "Labeling: kept %d/%d items (agreement %.3f); unparsed: %s=%d, %s=%d",
        summary["n_kept"], summary["n_items"], summary["agreement_rate"],
        name_a, summary["unparsed_a"], name_b, summary["unparsed_b"],
    )
    return LabelingResult(kept=kept, audit_rows=audit_rows, summary=summary)


def _summarize(
    items: Sequence[QAItem],
    kept: Sequence[QAItem],
    audit_rows: Sequence[dict],
    scheme: LabelScheme,
    name_a: str,
    name_b: str,
) -> dict:
    n = len(items)
    summary = {
        "labeler_a": name_a,
        "labeler_b": name_b,
        "n_items": n,
        "n_kept": len(kept),
        "agreement_rate": len(kept) / n if n else 0.0,
        "unparsed_a": sum(1 for r in audit_rows if not r["label_a"]),
        "unparsed_b": sum(1 for r in audit_rows if not r["label_b"]),
        "kept_per_category": {c: 0 for c in scheme.categories},
    }
    summary["kept_per_category"].update(Counter(it.meta["category"] for it in kept))
    if scheme.is_hierarchical:
        summary["kept_per_parent"] = {p: 0 for p in scheme.parents}
        summary["kept_per_parent"].update(Counter(it.meta["parent_category"] for it in kept))
        summary["n_agree_parent"] = sum(1 for r in audit_rows if r["agree_parent"])
    return summary


def write_labeling_outputs(result: LabelingResult, out_dir: str | Path) -> dict[str, Path]:
    """Write the kept items, the audit CSV and a summary JSON into out_dir (atomically)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / LABELED_ITEMS_FILE
    audit_path = out_dir / AUDIT_FILE
    summary_path = out_dir / SUMMARY_FILE

    write_items(items_path, result.kept)

    tmp = audit_path.with_name(audit_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerows(result.audit_rows)
    os.replace(tmp, audit_path)

    write_text_atomic(summary_path, json.dumps(result.summary, indent=2, ensure_ascii=False))
    return {"items": items_path, "audit": audit_path, "summary": summary_path}
