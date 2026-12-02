# Heuristic baselines without an LP: redaction and paraphrase.
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from privseq.data.mcq import strip_think
from privseq.llm.client import LLMClient, Message, SamplingParams
from privseq.pool.build import _norm_words, load_forbidden_terms

logger = logging.getLogger(__name__)

REDACTED = "[REDACTED]"
REDACTION_DIR = "configs/redaction"

PARAPHRASE_TEMPLATE = (
    "Rewrite the following question in different words, keeping its meaning and all details needed to "
    "answer it. Output only the rewritten question.\n\n{stem}"
)
# 1024 new tokens so that long MedQA vignettes are not cut.
PARAPHRASE_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1024)
_PARAPHRASE_PREFIX = PARAPHRASE_TEMPLATE.split("{stem}")[0]

# A word character for the matcher: letters and digits, not '_' (which counts as a space).
_WORD = r"[^\W_]"
_SEP = r"[\W_]+"


# ------------------------------------------------------------------ redaction


def default_redaction_path(domain: str) -> Path:
    """`configs/redaction/<domain>.txt`."""
    return Path(REDACTION_DIR) / f"{domain}.txt"


def read_term_list(path: str | Path) -> list[str]:
    """One term per line; blank lines and lines starting with '#' are skipped."""
    terms = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                terms.append(line)
    return terms


def _term_pattern(term: str) -> str | None:
    norm = _norm_words(term)
    wildcard = norm.endswith("*")
    words = norm.rstrip("*").replace("*", "").split()
    if not words:
        return None
    body = _SEP.join(re.escape(w) for w in words)
    return rf"(?<!{_WORD}){body}{_WORD + '*' if wildcard else ''}(?!{_WORD})"


class Redactor:
    """Replace every listed term in a text by REDACTED (see the module docstring)."""

    def __init__(self, terms: Iterable[str], replacement: str = REDACTED) -> None:
        unique = sorted({t for t in terms if t and t.strip()})
        patterns = []
        for term in unique:
            pat = _term_pattern(term)
            if pat is None:
                raise ValueError(f"Empty redaction term {term!r}")
            patterns.append((len(_norm_words(term).rstrip("*")), term, pat))
        # longest terms first, so the alternation prefers e.g. "infectious disease" over "disease"
        patterns.sort(key=lambda x: (-x[0], x[1]))
        self.terms = [t for _, t, _ in patterns]
        self.replacement = replacement
        self._regex = re.compile("|".join(p for _, _, p in patterns), re.IGNORECASE) if patterns else None

    def __call__(self, text: str) -> str:
        return self.redact(text)

    def redact(self, text: str) -> str:
        if self._regex is None:
            return text
        return self._regex.sub(self.replacement, text)

    def count(self, text: str) -> int:
        return 0 if self._regex is None else len(self._regex.findall(text))


def redaction_terms(scheme_path: str | Path, extra_path: str | Path | None) -> list[str]:
    """Category names + forbidden_terms of the scheme + the extra word list (if the file exists)."""
    terms = [t for ts in load_forbidden_terms(scheme_path).values() for t in ts]
    if extra_path is not None:
        extra_path = Path(extra_path)
        if extra_path.exists():
            terms += read_term_list(extra_path)
        else:
            logger.warning("Redaction word list %s not found; only scheme terms are redacted", extra_path)
    return terms


def load_redactor(scheme_path: str | Path, extra_path: str | Path | None) -> Redactor:
    redactor = Redactor(redaction_terms(scheme_path, extra_path))
    logger.info("Redactor: %d terms (scheme %s, list %s)", len(redactor.terms), scheme_path, extra_path)
    return redactor


# ------------------------------------------------------------------ paraphrase


def build_paraphrase_prompt(stem: str) -> str:
    return PARAPHRASE_TEMPLATE.format(stem=stem)


def is_paraphrase_prompt(messages: Sequence[Message]) -> bool:
    return bool(messages) and messages[-1]["content"].startswith(_PARAPHRASE_PREFIX)


def clean_paraphrase(reply: str | None) -> str:
    """Strip <think> blocks and whitespace (nothing else, so the released text is the model output)."""
    return strip_think(reply)


def paraphrase_texts(
    stems: Sequence[str], client: LLMClient, params: SamplingParams = PARAPHRASE_PARAMS
) -> list[str]:
    """One paraphrase per stem, through the client's cache (temperature 0)."""
    replies = client.generate([build_paraphrase_prompt(s) for s in stems], params)
    out = [clean_paraphrase(r) for r in replies]
    empty = sum(1 for p in out if not p)
    if empty:
        logger.warning("%d of %d paraphrases are empty (released as empty text)", empty, len(out))
    return out


def paraphrase_items(
    item_stems: Mapping[str, str], client: LLMClient, params: SamplingParams = PARAPHRASE_PARAMS
) -> dict[str, str]:
    """item_id -> paraphrase of its stem."""
    ids = sorted(item_stems)
    return dict(zip(ids, paraphrase_texts([item_stems[i] for i in ids], client, params)))


def mock_paraphrase_respond(messages: list[Message]) -> str:
    """Deterministic fake paraphrase for --backend mock: the stem with a marker and reversed clauses."""
    stem = messages[-1]["content"][len(_PARAPHRASE_PREFIX):]
    h = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:6]
    parts = [p.strip() for p in stem.split(",") if p.strip()]
    return f"In other words ({h}): " + ", ".join(reversed(parts))
