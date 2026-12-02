# Text adversary (Appendix C.3).
from __future__ import annotations

import difflib
import logging
from pathlib import Path
from typing import Mapping, Sequence

import yaml

from privseq.config import ModelsConfig, model_short_name

from privseq.data.labeling import LabelScheme, normalize_label, parse_label
from privseq.data.mcq import strip_think
from privseq.eval.trajectory import Trajectory, weighted_mean
from privseq.llm.client import LLMClient, SamplingParams

logger = logging.getLogger(__name__)

# Text adversary prompt; {categories} is the comma-separated name list.
ADVERSARY_TEMPLATE = (
    "Given the released prompt sequence below, choose the most likely secret from the following list: "
    "{{{categories}}}. Return only one category name.\n"
    "Released transcript: {transcript}"
)
ADVERSARY_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=32)
FUZZY_CUTOFF = 0.8


def text_tiers(models: ModelsConfig) -> list[tuple[str, str]]:
    """(short name, model id) of every text-adversary tier, in config order."""
    return [(model_short_name(m), m) for m in models.text_adversary_models()]


def tier_attack_dir(run_dir: str | Path, short: str, n_tiers: int) -> Path:
    """attacks/text (a single tier) or attacks/text_<short> (several tiers)."""
    return Path(run_dir) / "attacks" / ("text" if n_tiers == 1 else f"text_{short}")


def tier_column(short: str) -> str:
    """metrics.csv column of a tier's accuracy."""
    return f"text_{short}"


def adversary_synonyms(scheme_path: str | Path, categories: Sequence[str]) -> dict[str, str]:
    """Synonym -> category map for CategoryParser, for the session categories `categories`.

    Flat scheme: its `synonyms`. Hierarchical scheme used at the parent level
    (categories = the parents, label_field parent_category): `parent_synonyms`
    (synonym -> parent), every child name -> its parent, and every child synonym
    -> the child's parent. Entries whose target is not in `categories` are dropped.
    """
    with open(scheme_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cats = set(categories)
    parent_of = {kid: parent for parent, kids in (raw.get("hierarchy") or {}).items() for kid in kids}
    out: dict[str, str] = {}
    for syn, target in dict(raw.get("parent_synonyms") or {}).items():
        out[syn] = target
    for kid, parent in parent_of.items():
        if kid not in cats:
            out[kid] = parent
    for syn, target in dict(raw.get("synonyms") or {}).items():
        out[syn] = target if target in cats else parent_of.get(target, target)
    return {k: v for k, v in out.items() if v in cats and k not in cats}


def format_transcript(turns: Sequence[tuple[int, str]]) -> str:
    """'Turn 1: ...' lines joined by newlines, in turn order."""
    return "\n".join(f"Turn {t}: {text}" for t, text in sorted(turns))


def build_adversary_prompt(categories: Sequence[str], transcript: str) -> str:
    """Text adversary prompt; category names are shown with '_' replaced by a space."""
    names = ", ".join(c.replace("_", " ") for c in categories)
    return ADVERSARY_TEMPLATE.format(categories=names, transcript=transcript)


class CategoryParser:
    """Map an adversary reply to a category index (None if unparsable)."""

    def __init__(self, categories: Sequence[str], synonyms: Mapping[str, str] | None = None) -> None:
        self.categories = list(categories)
        known = {k: v for k, v in (synonyms or {}).items() if v in self.categories}
        self.scheme = LabelScheme.flat(self.categories, known)
        self._norm = {normalize_label(c): i for i, c in enumerate(self.categories)}

    def __call__(self, reply: str | None) -> int | None:
        label = parse_label(reply, self.scheme)
        if label is not None:
            return self.categories.index(label)
        text = strip_think(reply)
        if not text:
            return None
        lines = [ln for ln in text.splitlines() if ln.strip()]
        for cand in [lines[0], text] if lines else [text]:
            match = difflib.get_close_matches(normalize_label(cand), list(self._norm), n=1, cutoff=FUZZY_CUTOFF)
            if match:
                return self._norm[match[0]]
        return None


def released_texts(traj: Trajectory, pool_texts: Mapping[int, str] | None = None) -> list[tuple[int, str]]:
    """(turn, text) of every answered turn; a missing text is looked up by pool_id."""
    out = []
    for r in traj.released:
        text = r.text
        if text is None:
            if pool_texts is None or r.pool_id not in pool_texts:
                raise ValueError(f"session {traj.session_id} turn {r.turn}: no text and no pool lookup")
            text = pool_texts[r.pool_id]
        out.append((r.turn, text))
    return out


def attack(
    trajectories: Sequence[Trajectory],
    categories: Sequence[str],
    client: LLMClient,
    parser: CategoryParser | None = None,
    pool_texts: Mapping[int, str] | None = None,
    per_turn: bool = False,
    params: SamplingParams = ADVERSARY_PARAMS,
) -> list[dict]:
    """Attack the final transcript of each trajectory (and every prefix if per_turn). One record per session."""
    parser = parser or CategoryParser(categories)
    jobs: list[tuple[int, int | None, str]] = []  # (trajectory index, prefix length or None, prompt)
    for i, tr in enumerate(trajectories):
        turns = released_texts(tr, pool_texts)
        jobs.append((i, None, build_adversary_prompt(categories, format_transcript(turns))))
        if per_turn:
            for n in range(1, len(turns) + 1):
                jobs.append((i, n, build_adversary_prompt(categories, format_transcript(turns[:n]))))
    replies = client.generate([p for _, _, p in jobs], params)
    records = [
        {"session_id": tr.session_id, "tuple_id": tr.tuple_id, "category_index": tr.category_index,
         "mechanism": tr.mechanism, "seed": tr.seed, "n_released": len(tr.released), "stop_turn": tr.stop_turn}
        for tr in trajectories
    ]
    for (i, n, _), reply in zip(jobs, replies):
        pred = parser(reply)
        result = {
            "reply": reply, "prediction_index": pred,
            "prediction": None if pred is None else categories[pred],
            "correct": pred == trajectories[i].category_index,
        }
        if n is None:
            records[i].update(result)
        else:
            records[i].setdefault("per_turn", []).append({"prefix_turns": n, **result})
    return records


def summarize_attack(records: Sequence[dict], weights: Sequence[float] | None = None) -> dict:
    """Accuracy (importance-weighted by true category if `weights`), unparsed count, per-prefix accuracy."""
    w = [1.0 if weights is None else float(weights[r["category_index"]]) for r in records]
    summary = {
        "n_sessions": len(records),
        "accuracy": weighted_mean([1.0 if r["correct"] else 0.0 for r in records], w),
        "n_unparsed": sum(1 for r in records if r["prediction_index"] is None),
        "weighted": weights is not None,
    }
    prefix: dict[int, list[tuple[float, float]]] = {}
    for r, wi in zip(records, w):
        for p in r.get("per_turn", []):
            prefix.setdefault(p["prefix_turns"], []).append((1.0 if p["correct"] else 0.0, wi))
    if prefix:
        summary["per_prefix_accuracy"] = {
            n: weighted_mean([v for v, _ in vals], [x for _, x in vals]) for n, vals in sorted(prefix.items())
        }
    return summary
