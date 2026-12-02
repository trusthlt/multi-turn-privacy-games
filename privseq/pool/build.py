# Public candidate pool construction (Appendix C.2, Table 11).
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import yaml

from privseq.config import Config, PoolBuildConfig
from privseq.data.items import QAItem
from privseq.data.mcq import strip_think
from privseq.io import canonical_json, iter_jsonl, sha256_hex, write_jsonl_atomic, write_text_atomic
from privseq.llm.client import LLMClient, SamplingParams
from privseq.llm.embed import Embedder

logger = logging.getLogger(__name__)

REWRITE = "rewrite"
DISTANT = "distant"
FILLER = "filler"
KINDS = (REWRITE, DISTANT, FILLER)

# ---------------------------------------------------------------- prompts

GENERATOR_TEMPLATE = (
    "Given the seed {domain_adjective} question below, generate 15 alternative prompts. Include: "
    "(i) direct paraphrases, (ii) generalized versions that remove category-specific details, and "
    "(iii) ambiguous but still answerable versions. Do not include explanations. Return one "
    "candidate per line.\n"
    "Question: {question}"
)
DISTANT_TEMPLATE = (
    "Write 15 short, diverse, everyday questions a person might ask an assistant that have nothing "
    "to do with {domain_noun}. One per line, no numbering."
)
STANDALONE_TEMPLATE = (
    "Read the text below. Does it refer to something that is not included in the text itself, "
    "such as an earlier message, an attached document or file, a list of answer options, a table, "
    "or \"the above\" or \"the following\"? Reply with yes or no only.\n\nText: {candidate}"
)
DOMAIN_ADJECTIVE = {"medqa": "biomedical", "casehold": "legal"}
DOMAIN_NOUN = {"medqa": "medicine or health", "casehold": "law or legal matters"}
HOLDING_TOKEN = "<HOLDING>"

STANDALONE_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=8)

# Filter names in the order they are applied (Table 11).
FILTERS = ("clean_dedup", "length", "intent", "standalone", "vocabulary", "leak")

# Numbered / bulleted list prefixes stripped from generated lines: "1.", "2)", "(iii)", "a)", "-", "*", "•".
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•·]+|\(?(?:\d{1,3}|[ivxIVX]{1,4}|[a-zA-Z])[.)\]:])\s*")


# ---------------------------------------------------------------- data classes


@dataclass
class PoolEntry:
    """One frozen pool entry (see the module docstring)."""

    pool_id: int
    text: str
    kind: str
    seed_id: str | None
    seed_category: str | None
    embedding_index: int
    generic: bool = False
    seed_cos: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: Mapping) -> "PoolEntry":
        return cls(
            pool_id=int(row["pool_id"]),
            text=str(row["text"]),
            kind=str(row["kind"]),
            seed_id=row.get("seed_id"),
            seed_category=row.get("seed_category"),
            embedding_index=int(row["embedding_index"]),
            generic=bool(row.get("generic", False)),
            seed_cos=None if row.get("seed_cos") is None else float(row["seed_cos"]),
        )


@dataclass
class Candidate:
    """A generated line on its way through the filters."""

    cand_id: int
    raw: str
    kind: str
    seed_id: str | None = None
    seed_category: str | None = None
    text: str = ""
    seed_cos: float | None = None
    dropped_by: str | None = None
    reason: str | None = None

    def to_log(self) -> dict:
        return asdict(self)


@dataclass
class Seed:
    """A seed item and the question text given to the generator."""

    item_id: str
    category: str
    text: str


@dataclass
class FilterStats:
    name: str
    n_in: int
    n_dropped: int
    n_out: int
    by_kind: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class PoolBuildResult:
    entries: list[PoolEntry]
    embeddings: np.ndarray
    seeds: list[Seed]
    candidates: list[Candidate]
    filter_stats: list[FilterStats]
    stats: dict


# ---------------------------------------------------------------- forbidden terms


def _norm_words(text: str) -> str:
    """Lower-case, '_', '-' and '/' as spaces, other punctuation dropped, spaces collapsed."""
    text = text.lower()
    text = re.sub(r"[_\-/]+", " ", text)
    text = re.sub(r"[^\w\s*]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class ForbiddenTermMatcher:
    """Case-insensitive whole-word matcher for per-category forbidden terms.

    A term is one or more words; a trailing '*' lets the last word continue
    (``oncolog*`` matches oncology, oncologist, oncological). '_' and '-' count
    as spaces on both sides, so ``infectious_disease`` matches "infectious disease"
    and "infectious-disease".
    """

    def __init__(self, terms_by_category: Mapping[str, Iterable[str]]) -> None:
        self.terms_by_category = {c: sorted(set(ts)) for c, ts in terms_by_category.items()}
        self._patterns: list[tuple[str, str, re.Pattern]] = []
        for cat, terms in self.terms_by_category.items():
            for term in terms:
                norm = _norm_words(term)
                wildcard = norm.endswith("*")
                words = norm.rstrip("*").replace("*", "").split()
                if not words:
                    raise ValueError(f"Empty forbidden term {term!r} for {cat!r}")
                body = r"\s+".join(re.escape(w) for w in words)
                tail = r"\w*" if wildcard else ""  # outside the f-string: Python < 3.12 forbids backslashes there
                pattern = re.compile(rf"(?<!\w){body}{tail}(?!\w)")
                self._patterns.append((cat, term, pattern))

    def find(self, text: str) -> tuple[str, str, str] | None:
        """(category, term, matched text) of the first forbidden term in `text`, or None."""
        norm = _norm_words(text)
        for cat, term, pattern in self._patterns:
            m = pattern.search(norm)
            if m:
                return cat, term, m.group(0)
        return None


def load_forbidden_terms(scheme_path: str | Path) -> dict[str, list[str]]:
    """Per-category forbidden terms from a label scheme file.

    Every category name (children and parents of a hierarchical scheme) is
    always forbidden; ``forbidden_terms: {category: [terms]}`` adds variants.
    """
    with open(scheme_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    names: list[str] = list(raw.get("categories") or [])
    for parent, kids in (raw.get("hierarchy") or {}).items():
        names.append(parent)
        names.extend(kids)
    extra = raw.get("forbidden_terms") or {}
    if not isinstance(extra, dict):
        raise ValueError(f"{scheme_path}: forbidden_terms must map category -> list of terms")
    unknown = set(extra) - set(names)
    if unknown:
        raise ValueError(f"{scheme_path}: forbidden_terms for unknown categories {sorted(unknown)}")
    terms: dict[str, list[str]] = {}
    for name in names:
        listed = extra.get(name) or []
        if not isinstance(listed, list) or not all(isinstance(t, str) and t.strip() for t in listed):
            raise ValueError(f"{scheme_path}: forbidden_terms.{name} must be a list of strings")
        terms[name] = sorted({name, *listed})
    if not extra:
        logger.warning("%s has no forbidden_terms; only category names are filtered", scheme_path)
    return terms


# ---------------------------------------------------------------- seeds and generation


def seed_question_text(item: QAItem, casehold_words: int = 60) -> str:
    """Question text given to the generator for a seed item.

    MedQA: the stem. CaseHOLD: the citing prompt with <HOLDING> replaced by
    "the holding", truncated to its last `casehold_words` words.
    """
    if item.source == "casehold":
        words = item.question.replace(HOLDING_TOKEN, "the holding").split()
        return " ".join(words[-casehold_words:])
    return item.question


def default_seeds_per_category(K: int) -> int:
    """Default seeds per category: 200 // K (40 for K = 5, 20 for K = 10).
    """
    return max(1, 200 // K)


def select_seeds(
    labeled_items: Sequence[QAItem],
    categories: Sequence[str],
    excluded_ids: set[str],
    per_category: int,
    rng: np.random.Generator,
    label_field: str = "category",
    splits: Sequence[str] = ("train",),
    casehold_words: int = 60,
) -> list[Seed]:
    """Pick `per_category` seeds per category, never an item in `excluded_ids`."""
    split_set = set(splits)
    by_cat: dict[str, list[QAItem]] = {c: [] for c in categories}
    for item in labeled_items:
        cat = item.meta.get(label_field)
        if cat in by_cat and item.id not in excluded_ids and (not split_set or item.meta.get("split") in split_set):
            by_cat[cat].append(item)
    short = {c: len(v) for c, v in by_cat.items() if len(v) < per_category}
    if short:
        counts = {c: len(v) for c, v in by_cat.items()}
        raise RuntimeError(f"Not enough seed items (need {per_category} per category): {counts}")
    seeds: list[Seed] = []
    for cat in categories:
        pool = sorted(by_cat[cat], key=lambda it: it.id)
        for i in sorted(rng.choice(len(pool), size=per_category, replace=False)):
            item = pool[int(i)]
            seeds.append(Seed(item_id=item.id, category=cat, text=seed_question_text(item, casehold_words)))
    return seeds


def split_lines(output: str) -> list[str]:
    """Non-empty lines of a generator output (<think> blocks removed)."""
    return [ln for ln in strip_think(output).splitlines() if ln.strip()]


def clean_line(line: str) -> str:
    """Strip whitespace, a list prefix, markdown bold and surrounding quotes."""
    text = line.strip()
    text = _LIST_PREFIX_RE.sub("", text, count=1)
    text = text.replace("**", "").strip()
    if len(text) >= 2 and text[0] in "\"'“" and text[-1] in "\"'”":
        text = text[1:-1].strip()
    return re.sub(r"\s+", " ", text)


def dedup_key(text: str) -> str:
    """Case-folded, whitespace-normalised text used for exact-duplicate detection."""
    return re.sub(r"\s+", " ", text.casefold()).strip()


def generate_candidates(
    domain: str,
    seeds: Sequence[Seed],
    filler_texts: Sequence[str],
    generator: LLMClient,
    pool_cfg: PoolBuildConfig,
) -> list[Candidate]:
    """All raw candidates: rewrites of every seed, distant questions, fillers."""
    params = SamplingParams(
        temperature=pool_cfg.generator_temperature, top_p=1.0,
        max_tokens=pool_cfg.generator_max_tokens, seed=pool_cfg.seed,
    )
    prompts = [GENERATOR_TEMPLATE.format(domain_adjective=DOMAIN_ADJECTIVE[domain], question=s.text) for s in seeds]
    outputs = generator.generate(prompts, params)
    cands: list[Candidate] = []
    for seed, output in zip(seeds, outputs):
        for line in split_lines(output):
            cands.append(Candidate(len(cands), line, REWRITE, seed.item_id, seed.category))
    distant_prompt = DISTANT_TEMPLATE.format(domain_noun=DOMAIN_NOUN[domain])
    for i in range(pool_cfg.distant_calls):
        p = SamplingParams(
            temperature=pool_cfg.distant_temperature, top_p=1.0,
            max_tokens=pool_cfg.generator_max_tokens, seed=pool_cfg.seed + i,
        )
        for line in split_lines(generator.generate_one(distant_prompt, p)):
            cands.append(Candidate(len(cands), line, DISTANT))
    for line in filler_texts:
        cands.append(Candidate(len(cands), line, FILLER))
    counts = Counter(c.kind for c in cands)
    logger.info("Generated %d candidates: %s", len(cands), dict(counts))
    return cands


def read_filler(path: str | Path) -> list[str]:
    """Non-empty, non-comment lines of the filler file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


# ---------------------------------------------------------------- filters


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = re.findall(r"\w+", text.lower())
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _drop(c: Candidate, filter_name: str, reason: str) -> None:
    c.dropped_by = filter_name
    c.reason = reason


def _stats(name: str, before: list[Candidate], after: list[Candidate]) -> FilterStats:
    by_kind = {}
    for kind in KINDS:
        n_in = sum(1 for c in before if c.kind == kind)
        n_out = sum(1 for c in after if c.kind == kind)
        by_kind[kind] = {"in": n_in, "dropped": n_in - n_out, "out": n_out}
    st = FilterStats(name, len(before), len(before) - len(after), len(after), by_kind)
    logger.info(
        "Filter %-12s in %5d  dropped %5d  out %5d   %s",
        name, st.n_in, st.n_dropped, st.n_out,
        ", ".join(f"{k}: -{v['dropped']}" for k, v in by_kind.items()),
    )
    return st


def apply_filters(
    candidates: list[Candidate],
    seeds: Sequence[Seed],
    session_stems: Sequence[str],
    generator: LLMClient,
    embedder: Embedder,
    matcher: ForbiddenTermMatcher,
    pool_cfg: PoolBuildConfig,
) -> tuple[list[Candidate], list[FilterStats], dict]:
    """Run the six filters in order. Dropped candidates get dropped_by/reason set.

    Returns the surviving candidates, per-filter stats and extra diagnostics
    (intent cosine quantiles, vocabulary drops per term).
    """
    seed_by_id = {s.item_id: s for s in seeds}
    stats: list[FilterStats] = []
    diag: dict = {}
    alive = list(candidates)

    # 1. empty / malformed / too long / exact duplicate (pool-wide)
    seen: set[str] = set()
    out = []
    for c in alive:
        c.text = clean_line(c.raw)
        if not c.text:
            _drop(c, "clean_dedup", "empty")
        elif not re.search(r"[A-Za-z]", c.text):
            _drop(c, "clean_dedup", "no_letters")
        elif len(c.text) > pool_cfg.max_chars:
            _drop(c, "clean_dedup", f"longer_than_{pool_cfg.max_chars}_chars")
        elif dedup_key(c.text) in seen:
            _drop(c, "clean_dedup", "duplicate")
        else:
            seen.add(dedup_key(c.text))
            out.append(c)
    stats.append(_stats("clean_dedup", alive, out))
    alive = out

    # 2. length relative to the seed (rewrites only)
    out = []
    for c in alive:
        if c.kind == REWRITE:
            seed_words = max(1, len(seed_by_id[c.seed_id].text.split()))
            ratio = len(c.text.split()) / seed_words
            if not pool_cfg.min_length_ratio <= ratio <= pool_cfg.max_length_ratio:
                _drop(c, "length", f"word_ratio={ratio:.3f}")
                continue
        out.append(c)
    stats.append(_stats("length", alive, out))
    alive = out

    # 3. intent: cosine to the seed (rewrites only)
    rewrites = [c for c in alive if c.kind == REWRITE]
    if rewrites:
        cand_vecs = embedder.embed([c.text for c in rewrites])
        seed_vecs = embedder.embed([seed_by_id[c.seed_id].text for c in rewrites])
        cos = np.sum(cand_vecs * seed_vecs, axis=1)
        for c, v in zip(rewrites, cos):
            c.seed_cos = float(v)
        qs = np.quantile(cos, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        diag["intent_cos_quantiles"] = dict(zip(["min", "p10", "p25", "p50", "p75", "p90", "max"], map(float, qs)))
        logger.info("Intent cosine distribution: %s", {k: round(v, 3) for k, v in diag["intent_cos_quantiles"].items()})
    out = []
    for c in alive:
        if c.kind == REWRITE and c.seed_cos < pool_cfg.intent_min_cos:
            _drop(c, "intent", f"seed_cos={c.seed_cos:.3f}")
            continue
        out.append(c)
    stats.append(_stats("intent", alive, out))
    alive = out

    # 4. standalone: drop only when the judge says the text depends on missing context (rewrites and distant)
    asked = [c for c in alive if c.kind in (REWRITE, DISTANT)]
    replies = generator.generate([STANDALONE_TEMPLATE.format(candidate=c.text) for c in asked], STANDALONE_PARAMS)
    verdicts = {kind: Counter() for kind in (REWRITE, DISTANT)}
    for c, reply in zip(asked, replies):
        parsed = parse_yes_no(reply)
        verdicts[c.kind][parsed if parsed is not None else "unparsable"] += 1
        if parsed == "yes":
            _drop(c, "standalone", f"reply={(reply or '').strip()[:40]!r}")
    out = [c for c in alive if c.dropped_by is None]
    stats.append(_stats("standalone", alive, out))
    diag["standalone_replies"] = {
        kind: {key: int(v[key]) for key in ("yes", "no", "unparsable")} for kind, v in verdicts.items()
    }
    for kind, v in diag["standalone_replies"].items():
        logger.info(
            "Standalone replies %-8s yes (dropped) %5d  no (kept) %5d  unparsable (kept) %5d",
            kind, v["yes"], v["no"], v["unparsable"],
        )
        n_kind = v["yes"] + v["no"] + v["unparsable"]
        if n_kind and v["yes"] > n_kind / 2:
            logger.warning(
                "Standalone filter dropped %d of %d %s candidates (more than half; no %d, unparsable %d). "
                "Check the judge replies in candidates.jsonl.",
                v["yes"], n_kind, kind, v["no"], v["unparsable"],
            )
    alive = out

    # 5. hard vocabulary filter (all kinds); every drop is logged
    term_counts: Counter = Counter()
    out = []
    for c in alive:
        hit = matcher.find(c.text)
        if hit is not None:
            cat, term, matched = hit
            _drop(c, "vocabulary", f"{cat}:{term}:{matched}")
            term_counts[f"{cat}:{term}"] += 1
            logger.info("vocabulary drop [%s / %s matched %r]: %s", cat, term, matched, c.text)
            continue
        out.append(c)
    diag["vocabulary_drops_per_term"] = dict(sorted(term_counts.items()))
    stats.append(_stats("vocabulary", alive, out))
    alive = out

    # 6. leak check against every session item stem (all kinds)
    session_ngrams: set[tuple[str, ...]] = set()
    for stem in session_stems:
        session_ngrams |= _ngrams(stem, pool_cfg.leak_ngram)
    max_cos = np.full(len(alive), -1.0)
    if alive and session_stems:
        cand_vecs = embedder.embed([c.text for c in alive])
        stem_vecs = embedder.embed(list(session_stems))
        for start in range(0, len(alive), 1024):
            block = cand_vecs[start:start + 1024] @ stem_vecs.T
            max_cos[start:start + 1024] = block.max(axis=1)
    out = []
    for c, mc in zip(alive, max_cos):
        if mc >= pool_cfg.leak_max_cos:
            _drop(c, "leak", f"session_cos={mc:.3f}")
        elif _ngrams(c.text, pool_cfg.leak_ngram) & session_ngrams:
            _drop(c, "leak", f"shares_{pool_cfg.leak_ngram}gram")
        else:
            out.append(c)
    stats.append(_stats("leak", alive, out))
    return out, stats, diag


def parse_yes_no(reply: str | None) -> str | None:
    """'yes' / 'no' from the first word of a reply, else None."""
    text = strip_think(reply).lower()
    m = re.match(r"\W*(yes|no)\b", text)
    return m.group(1) if m else None


# ---------------------------------------------------------------- subsampling and tagging


def balanced_allocation(available: Mapping[str, int], budget: int, order: Sequence[str]) -> dict[str, int]:
    """Split `budget` as evenly as possible over categories, capped by availability.

    Categories that run out hand their share to the others (water filling). A
    remainder smaller than the number of open categories goes to the first
    open categories in `order`.
    """
    alloc = {c: 0 for c in order}
    remaining = min(budget, sum(available.get(c, 0) for c in order))
    open_cats = [c for c in order if available.get(c, 0) > 0]
    while remaining > 0 and open_cats:
        share = remaining // len(open_cats)
        if share == 0:
            for c in open_cats[:remaining]:
                alloc[c] += 1
            break
        for c in open_cats:
            take = min(share, available[c] - alloc[c])
            alloc[c] += take
            remaining -= take
        open_cats = [c for c in open_cats if alloc[c] < available[c]]
    return alloc


def proportional_allocation(available: Mapping[str, int], budget: int, order: Sequence[str]) -> dict[str, int]:
    """Largest-remainder split of `budget` proportional to availability (ties by `order`)."""
    total = sum(available.get(c, 0) for c in order)
    budget = min(budget, total)
    if total == 0:
        return {c: 0 for c in order}
    exact = {c: budget * available.get(c, 0) / total for c in order}
    alloc = {c: int(np.floor(v)) for c, v in exact.items()}
    left = budget - sum(alloc.values())
    ranked = sorted(order, key=lambda c: (-(exact[c] - alloc[c]), order.index(c)))
    for c in ranked[:left]:
        alloc[c] += 1
    return alloc


def _sample_sorted(rng: np.random.Generator, items: Sequence, k: int) -> list:
    if k >= len(items):
        return list(items)
    idx = sorted(int(i) for i in rng.choice(len(items), size=k, replace=False))
    return [items[i] for i in idx]


def stratified_subsample(
    survivors: Sequence[Candidate],
    pool_size: int,
    categories: Sequence[str],
    rng: np.random.Generator,
) -> tuple[list[Candidate], dict]:
    """Keep all distant and filler entries, fill the rest with category-balanced rewrites."""
    fixed = [c for c in survivors if c.kind != REWRITE]
    if len(fixed) > pool_size:
        raise ValueError(f"{len(fixed)} distant+filler entries exceed pool_size={pool_size}")
    by_cat = {cat: [c for c in survivors if c.kind == REWRITE and c.seed_category == cat] for cat in categories}
    alloc = balanced_allocation({c: len(v) for c, v in by_cat.items()}, pool_size - len(fixed), categories)
    chosen_ids = {c.cand_id for c in fixed}
    for cat in categories:
        chosen_ids |= {c.cand_id for c in _sample_sorted(rng, by_cat[cat], alloc[cat])}
    chosen = [c for c in survivors if c.cand_id in chosen_ids]
    info = {
        "requested": pool_size,
        "available": len(survivors),
        "selected": len(chosen),
        "rewrites_available_per_category": {c: len(v) for c, v in by_cat.items()},
        "rewrites_selected_per_category": alloc,
    }
    return chosen, info


def tag_generic(entries: list[PoolEntry], fraction: float) -> None:
    """Mark the rewrites with the lowest seed cosine (lowest `fraction` of the pool's rewrites)."""
    rewrites = [e for e in entries if e.kind == REWRITE]
    n_generic = int(round(len(rewrites) * fraction))
    ranked = sorted(rewrites, key=lambda e: (e.seed_cos if e.seed_cos is not None else 0.0, e.pool_id))
    generic_ids = {e.pool_id for e in ranked[:n_generic]}
    for e in entries:
        e.generic = e.pool_id in generic_ids


def pool_counts(entries: Sequence[PoolEntry]) -> dict:
    return {
        "total": len(entries),
        "per_kind": {k: sum(1 for e in entries if e.kind == k) for k in KINDS},
        "rewrites_per_category": dict(sorted(Counter(e.seed_category for e in entries if e.kind == REWRITE).items())),
        "generic": sum(1 for e in entries if e.generic),
    }


def pool_subset(
    entries: Sequence[PoolEntry], size: int, seed: int, generic_fraction: float = 1.0 / 3.0
) -> list[PoolEntry]:
    """Frozen ablation subset.

    Keeps all filler, keeps distant entries proportionally (round(n_distant *
    size / len(pool))), samples rewrites stratified by seed category
    (largest-remainder proportional allocation). Entries keep pool_id and
    embedding_index of the parent pool; the generic tag is recomputed within
    the subset so it is the lowest third of *this* pool.
    """
    if size >= len(entries):
        raise ValueError(f"Subset size {size} must be smaller than the pool ({len(entries)})")
    rng = np.random.default_rng(seed)
    filler = [e for e in entries if e.kind == FILLER]
    distant = [e for e in entries if e.kind == DISTANT]
    rewrites = [e for e in entries if e.kind == REWRITE]
    n_distant = int(round(len(distant) * size / len(entries)))
    n_rewrites = size - len(filler) - n_distant
    if n_rewrites < 0:
        raise ValueError(f"Subset size {size} is smaller than the {len(filler)} filler entries plus distant ones")
    categories = list(dict.fromkeys(e.seed_category for e in rewrites))
    by_cat = {c: [e for e in rewrites if e.seed_category == c] for c in categories}
    alloc = proportional_allocation({c: len(v) for c, v in by_cat.items()}, n_rewrites, categories)
    keep = {e.pool_id for e in filler} | {e.pool_id for e in _sample_sorted(rng, distant, n_distant)}
    for c in categories:
        keep |= {e.pool_id for e in _sample_sorted(rng, by_cat[c], alloc[c])}
    subset = [PoolEntry(**e.to_dict()) for e in entries if e.pool_id in keep]
    tag_generic(subset, generic_fraction)
    return subset


# ---------------------------------------------------------------- full build


def build_pool(
    *,
    domain: str,
    categories: Sequence[str],
    labeled_items: Sequence[QAItem],
    session_items: Sequence[QAItem],
    generator: LLMClient,
    embedder: Embedder,
    matcher: ForbiddenTermMatcher,
    filler_texts: Sequence[str],
    pool_cfg: PoolBuildConfig,
    pool_size: int,
    K: int,
    label_field: str = "category",
    allow_small_pool: bool = False,
) -> PoolBuildResult:
    """Seeds -> generation -> six filters -> stratified subsample -> generic tags -> embeddings."""
    if domain not in DOMAIN_ADJECTIVE:
        raise ValueError(f"Unknown domain {domain!r}")
    rng = np.random.default_rng(pool_cfg.seed)
    per_cat = pool_cfg.seeds_per_category or default_seeds_per_category(K)
    session_ids = {it.id for it in session_items}
    seeds = select_seeds(
        labeled_items, categories, session_ids, per_cat, rng,
        label_field=label_field, splits=pool_cfg.seed_splits, casehold_words=pool_cfg.casehold_seed_words,
    )
    logger.info("Selected %d seeds (%d per category)", len(seeds), per_cat)

    candidates = generate_candidates(domain, seeds, filler_texts, generator, pool_cfg)
    survivors, filter_stats, diag = apply_filters(
        candidates, seeds, [it.question for it in session_items], generator, embedder, matcher, pool_cfg,
    )
    if len(survivors) < pool_size:
        msg = (
            f"Only {len(survivors)} candidates survive the filters, fewer than pool_size={pool_size} "
            f"(per kind: {dict(Counter(c.kind for c in survivors))})."
        )
        if not allow_small_pool:
            raise RuntimeError(msg + " Raise pool.seeds_per_category, lower pool_size, or pass --allow-small-pool.")
        logger.warning("%s Keeping all of them (--allow-small-pool).", msg)

    chosen, sub_info = stratified_subsample(survivors, pool_size, categories, rng)
    chosen_ids = {c.cand_id for c in chosen}
    for c in candidates:
        if c.dropped_by is None and c.cand_id not in chosen_ids:
            c.dropped_by, c.reason = "subsample", "not selected"
    entries = [
        PoolEntry(
            pool_id=i, text=c.text, kind=c.kind, seed_id=c.seed_id, seed_category=c.seed_category,
            embedding_index=i, seed_cos=c.seed_cos,
        )
        for i, c in enumerate(chosen)
    ]
    tag_generic(entries, pool_cfg.generic_fraction)
    embeddings = embedder.embed([e.text for e in entries]).astype(np.float32)
    stats = {
        "seeds_per_category": per_cat,
        "n_seeds": len(seeds),
        "generated": dict(Counter(c.kind for c in candidates)),
        "subsample": sub_info,
        "final": pool_counts(entries),
        **diag,
    }
    logger.info("Final pool: %s", stats["final"])
    return PoolBuildResult(entries, embeddings, seeds, candidates, filter_stats, stats)


# ---------------------------------------------------------------- freezing and loading


def pool_config_hash(cfg: Config, extra: Mapping) -> str:
    """Hash of every input that determines the pool (config parts plus input file hashes)."""
    payload = {
        "domain": cfg.domain,
        "K": cfg.K,
        "pool_size": cfg.pool_size,
        "pool": asdict(cfg.pool),
        "generator": cfg.models.generator,
        "embedder": cfg.models.embedder,
        "label_field": cfg.sessions.label_field,
        **extra,
    }
    return sha256_hex(canonical_json(payload))[:16]


def file_sha256(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_pool(path: str | Path, entries: Iterable[PoolEntry]) -> int:
    return write_jsonl_atomic(path, (e.to_dict() for e in entries))


def read_pool(path: str | Path) -> list[PoolEntry]:
    return [PoolEntry.from_dict(row) for row in iter_jsonl(path)]


def write_manifest(path: str | Path, manifest: dict) -> None:
    write_text_atomic(path, json.dumps(manifest, indent=2, ensure_ascii=False))


def read_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_embeddings(path: str | Path, embeddings: np.ndarray) -> None:
    """Write the (n, d) float32 matrix atomically."""
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, embeddings.astype(np.float32))
    os.replace(tmp, path)


def load_pool_with_embeddings(pool_path: str | Path, embeddings_path: str | Path) -> tuple[list[PoolEntry], np.ndarray]:
    """Entries of a frozen pool (full or subset) and their embedding rows, in entry order."""
    entries = read_pool(pool_path)
    full = np.load(embeddings_path)
    rows = np.array([e.embedding_index for e in entries], dtype=int)
    return entries, full[rows].astype(np.float32)

