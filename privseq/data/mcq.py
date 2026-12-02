# Shared helpers for multiple-choice prompts: option formatting and letter parsing.
from __future__ import annotations

import re
from typing import Iterable, Mapping

THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
OPTION_LETTERS = "ABCDE"


def strip_think(text: str | None) -> str:
    """Remove <think>...</think> blocks and surrounding whitespace (None -> '')."""
    if not text:
        return ""
    return THINK_RE.sub(" ", text).strip()


def format_options(options: Mapping[str, str]) -> str:
    """Options as 'A. text' lines in key order, one option per line.

    One option per line is used in every prompt (prefilter, judge, integrator)
    because CaseHOLD holdings are long sentences.
    """
    return "\n".join(f"{key}. {text}" for key, text in options.items())


def parse_letter(reply: str | None, letters: Iterable[str] = OPTION_LETTERS) -> str | None:
    """Return the first option letter in a reply, or None.

    Rules, in order:
    1. <think> blocks are dropped.
    2. If the whole reply, without punctuation and an 'Answer:'/'Option' prefix,
       is a single allowed letter (any case), that letter is returned.
    3. Otherwise the first *standalone upper-case* allowed letter is returned
       (so 'Answer: B' gives 'B', '(C) because ...' gives 'C', but the 'A' in
       'Answer' or the article 'a' are not taken).
    """
    allowed = "".join(sorted({str(x).upper() for x in letters}))
    text = strip_think(reply)
    if not text or not allowed:
        return None
    bare = re.sub(r"^(?:the\s+)?(?:final\s+)?(?:answer|option|letter)(?:\s+is)?\s*[:\-]?\s*", "", text, flags=re.I)
    bare = re.sub(r"[^\w]", "", bare)
    if len(bare) == 1 and bare.upper() in allowed:
        return bare.upper()
    match = re.search(rf"(?<![A-Za-z0-9])([{allowed}])(?![A-Za-z0-9])", text)
    return match.group(1) if match else None
