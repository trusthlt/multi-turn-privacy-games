# Oracle cost tables (Appendix C.2).
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from privseq.data.items import QAItem
from privseq.data.mcq import format_options, parse_letter
from privseq.data.sessions import SessionTable
from privseq.io import append_jsonl, iter_jsonl, sha256_hex
from privseq.llm.client import LLMClient, SamplingParams
from privseq.llm.embed import Embedder

logger = logging.getLogger(__name__)

# Judge prompt (options one per line, see privseq.data.mcq.format_options).
JUDGE_TEMPLATE = (
    "You are grading whether an answer text supports one of the options of a multiple-choice question. "
    "Use only the answer text. Do not answer the question yourself.\n"
    "Question: {stem}\n"
    "Options:\n"
    "{options}\n"
    "Answer text: {cached_answer}\n"
    "Which option does the answer text support? Reply with one letter, or N if it supports none or is unrelated."
)
JUDGE_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=8)
NONE_LETTER = "N"


def build_judge_prompt(item: QAItem, answer: str) -> str:
    return JUDGE_TEMPLATE.format(stem=item.question, options=format_options(item.options), cached_answer=answer)


def parse_judge(reply: str | None, option_keys: Iterable[str]) -> str:
    """Judged letter: one of the item's option keys, or 'N' (none, unrelated, unparsable)."""
    keys = [str(k).upper() for k in option_keys]
    letter = parse_letter(reply, letters=[*keys, NONE_LETTER])
    return letter if letter in keys else NONE_LETTER


def mock_judge_respond(messages: list[dict]) -> str:
    """Fake judge for --backend mock: supports option A when the answer text has an even length, else N."""
    answer = messages[-1]["content"].split("Answer text:", 1)[-1]
    return "A" if len(answer) % 2 == 0 else "N"


def cos01(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(cos + 1) / 2 between rows of two L2-normalised matrices, row by row."""
    return (np.sum(a * b, axis=1) + 1.0) / 2.0


class JudgeCache:
    """(answer sha256, item id) -> judged letter, persisted as an append-only JSONL file."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path is not None else None
        self._letters: dict[tuple[str, str], str] = {}
        if self.path is not None and self.path.exists():
            for row in iter_jsonl(self.path, skip_bad_lines=True):
                self._letters[(row["answer_sha"], row["item_id"])] = row["letter"]
            logger.info("Judge cache %s: %d judgments", self.path, len(self._letters))

    def __len__(self) -> int:
        return len(self._letters)

    def __contains__(self, key: tuple[str, str]) -> bool:
        return key in self._letters

    def get(self, key: tuple[str, str]) -> str | None:
        return self._letters.get(key)

    def add(self, rows: Sequence[dict]) -> None:
        """Store rows {answer_sha, item_id, letter, reply} in memory and append them to disk."""
        for row in rows:
            self._letters[(row["answer_sha"], row["item_id"])] = row["letter"]
        if self.path is not None and rows:
            append_jsonl(self.path, rows)


class OracleScorer:
    """Q(answer, item) with the judge, the judge cache and the optional similarity blend.

    Args:
        items: item id -> QAItem (at least every session item).
        judge: judge LLM client; None means cache-only (a missing judgment raises KeyError).
        cache_path: judge cache file (None keeps the cache in memory only).
        embedder: needed only when sim_weight > 0.
        sim_weight: w in Q = (1 - w) Q_task + w cos01(answer, gold option text).
        shortcut_cos: embedding shortcut threshold (module docstring); None disables it.
            Needs an embedder.
    """

    def __init__(
        self,
        items: Mapping[str, QAItem],
        judge: LLMClient | None,
        cache_path: str | Path | None,
        embedder: Embedder | None = None,
        sim_weight: float = 0.0,
        params: SamplingParams = JUDGE_PARAMS,
        shortcut_cos: float | None = None,
    ) -> None:
        if not 0.0 <= sim_weight <= 1.0:
            raise ValueError(f"sim_weight must be in [0, 1], got {sim_weight}")
        if sim_weight > 0 and embedder is None:
            raise ValueError("sim_weight > 0 needs an embedder")
        if shortcut_cos is not None and embedder is None:
            raise ValueError("the judge shortcut needs an embedder")
        self.items = items
        self.judge = judge
        self.cache = JudgeCache(cache_path)
        self.embedder = embedder
        self.sim_weight = sim_weight
        self.params = params
        self.shortcut_cos = shortcut_cos
        self.counts = {"shortcut": 0, "cached": 0, "judged": 0}
        self._unit: dict[str, np.ndarray] = {}  # text sha -> unit embedding (in-memory memo)

    # ------------------------------------------------------------ shortcut

    def _unit_vectors(self, texts: Sequence[str]) -> np.ndarray:
        shas = [sha256_hex(t) for t in texts]
        missing = {sha: t for sha, t in zip(shas, texts) if sha not in self._unit}
        if missing:
            vecs = self.embedder.embed(list(missing.values()))
            for sha, vec in zip(missing, vecs):
                self._unit[sha] = vec
        return np.stack([self._unit[sha] for sha in shas])

    def shortcut_text(self, item_id: str) -> str:
        """The text the answer is compared with: item stem + " " + gold option text."""
        item = self.items[item_id]
        return f"{item.question} {item.gold_text}"

    def shortcut_mask(self, answers: Sequence[str], item_ids: Sequence[str]) -> np.ndarray:
        """(len(answers), len(item_ids)) bool: True where the pair gets Q = 0 without a judge call."""
        if self.shortcut_cos is None or not answers or not item_ids:
            return np.zeros((len(answers), len(item_ids)), dtype=bool)
        a = self._unit_vectors(answers)
        g = self._unit_vectors([self.shortcut_text(i) for i in item_ids])
        return (a @ g.T) < self.shortcut_cos

    def _pair_shortcut(self, pairs: Sequence[tuple[str, str]]) -> list[bool]:
        answers = list(dict.fromkeys(a for a, _ in pairs))
        item_ids = list(dict.fromkeys(i for _, i in pairs))
        mask = self.shortcut_mask(answers, item_ids)
        row = {a: r for r, a in enumerate(answers)}
        col = {i: c for c, i in enumerate(item_ids)}
        return [bool(mask[row[a], col[i]]) for a, i in pairs]

    # ------------------------------------------------------------ judging

    def ensure_judged(self, pairs: Iterable[tuple[str, str]]) -> int:
        """Judge every (answer, item_id) pair not in the cache and not caught by the shortcut.

        Returns how many were judged.
        """
        todo: dict[tuple[str, str], tuple[str, str]] = {}
        for answer, item_id in pairs:
            key = (sha256_hex(answer), item_id)
            if key not in self.cache and key not in todo:
                todo[key] = (answer, item_id)
        if todo and self.shortcut_cos is not None:
            short = self._pair_shortcut(list(todo.values()))
            self.counts["shortcut"] += sum(short)
            todo = {k: v for (k, v), s in zip(todo.items(), short) if not s}
        return self._judge_missing(todo)

    def _judge_missing(self, todo: dict[tuple[str, str], tuple[str, str]]) -> int:
        """Judge the given (sha, item_id) -> (answer, item_id) pairs and cache the letters."""
        if not todo:
            return 0
        if self.judge is None:
            raise KeyError(
                f"{len(todo)} judgments are not cached and no judge LLM was given; "
                "run scripts/04_cost_tables.py first"
            )
        keys = list(todo)
        prompts = [build_judge_prompt(self.items[item_id], answer) for answer, item_id in todo.values()]
        replies = self.judge.generate(prompts, self.params)
        rows = []
        for (sha, item_id), reply in zip(keys, replies):
            letter = parse_judge(reply, self.items[item_id].options)
            rows.append({"answer_sha": sha, "item_id": item_id, "letter": letter, "reply": reply})
        self.cache.add(rows)
        self.counts["judged"] += len(rows)
        return len(rows)

    def q_task(self, answers: Sequence[str], item_ids: Sequence[str]) -> np.ndarray:
        """(len(answers), len(item_ids)) matrix of Q_task in {0, 1}.

        Order per pair: shortcut (Q = 0), else judge cache, else a judge call.
        """
        short = self.shortcut_mask(answers, item_ids)
        shas = [sha256_hex(a) for a in answers]
        todo: dict[tuple[str, str], tuple[str, str]] = {}
        n_cached = 0
        for r, (answer, sha) in enumerate(zip(answers, shas)):
            for c, item_id in enumerate(item_ids):
                if short[r, c]:
                    continue
                key = (sha, item_id)
                if key in self.cache:
                    n_cached += 1
                elif key not in todo:
                    todo[key] = (answer, item_id)
        self.counts["shortcut"] += int(short.sum())
        self.counts["cached"] += n_cached
        self._judge_missing(todo)
        q = np.zeros((len(answers), len(item_ids)), dtype=np.float64)
        for c, item_id in enumerate(item_ids):
            gold = self.items[item_id].gold_key
            for r, sha in enumerate(shas):
                if not short[r, c]:
                    q[r, c] = 1.0 if self.cache.get((sha, item_id)) == gold else 0.0
        return q

    def q(self, answers: Sequence[str], item_ids: Sequence[str]) -> np.ndarray:
        """(len(answers), len(item_ids)) matrix of Q in [0, 1] (Q_task when sim_weight = 0)."""
        q = self.q_task(answers, item_ids)
        w = self.sim_weight
        if w == 0.0:
            return q
        a = self.embedder.embed(list(answers))
        g = self.embedder.embed([self.items[i].gold_text for i in item_ids])
        sim = (a @ g.T + 1.0) / 2.0
        return (1.0 - w) * q + w * sim


class OracleCostBuilder:
    """`cost_builder(pool_ids, tuple_id, t) -> (M, K)` cost matrix c = 1 - Q.

    Args:
        scorer: the OracleScorer (judge + caches).
        sessions: session table (defines the paired items q_{s,t} of each tuple).
        pool_answers: pool_id -> cached external answer.
        filler_ids: pool ids of kind `filler`; they get Q = 0 everywhere without any call.
    """

    def __init__(
        self,
        scorer: OracleScorer,
        sessions: SessionTable,
        pool_answers: Mapping[int, str],
        filler_ids: Iterable[int] | None = None,
    ) -> None:
        self.scorer = scorer
        self.sessions = sessions
        self.pool_answers = pool_answers
        self.K = sessions.K
        self.filler_ids = {int(p) for p in (filler_ids or ())}
        self.filler_cells = 0

    def stats(self) -> dict[str, int]:
        """Counts since construction: shortcut, cached, judged (scorer) and filler cells."""
        return {**self.scorer.counts, "filler": self.filler_cells}

    def _non_filler(self, pool_ids: Sequence[int]) -> list[int]:
        return [int(p) for p in pool_ids if int(p) not in self.filler_ids]

    def _answers(self, pool_ids: Sequence[int]) -> list[str]:
        try:
            return [self.pool_answers[int(p)] for p in pool_ids]
        except KeyError as exc:
            raise KeyError(f"No cached external answer for pool id {exc}; run scripts/03_cache_answers.py") from None

    def q_table(self, pool_ids: Sequence[int], tuple_id: int, t: int) -> np.ndarray:
        """(M, K) matrix Q(o, s) against the paired items of tuple `tuple_id` at turn t (1-based).

        Filler rows are 0 without any call.
        """
        rows = [r for r, p in enumerate(pool_ids) if int(p) not in self.filler_ids]
        q = np.zeros((len(pool_ids), self.K), dtype=np.float64)
        self.filler_cells += (len(pool_ids) - len(rows)) * self.K
        if rows:
            answers = self._answers([pool_ids[r] for r in rows])
            q[rows] = self.scorer.q(answers, self.sessions.paired_items(tuple_id, t))
        return q

    def __call__(self, pool_ids: Sequence[int], tuple_id: int, t: int) -> np.ndarray:
        return 1.0 - self.q_table(pool_ids, tuple_id, t)

    def precompute(self, tuple_ids: Sequence[int], pool_ids: Sequence[int]) -> int:
        """Judge every pool entry against every item of the given tuples (all turns).

        Filler entries are skipped (Q = 0) and pairs caught by the shortcut are
        not judged. Works tuple by tuple; each tuple's judgments are appended to
        the judge cache before the next starts, so an interrupted run resumes at
        the first unfinished tuple. Returns the number of new judgments.
        """
        answers = self._answers(self._non_filler(pool_ids))
        total = 0
        for n, tid in enumerate(tuple_ids, start=1):
            item_ids = [i for t in range(1, self.sessions.T + 1) for i in self.sessions.paired_items(tid, t)]
            new = self.scorer.ensure_judged((a, i) for a in answers for i in item_ids)
            total += new
            logger.info("tuple %d (%d/%d): %d new judgments (%d total)", tid, n, len(tuple_ids), new, total)
        return total

    def dense_q_task(self, tuple_ids: Sequence[int], pool_ids: Sequence[int]) -> np.ndarray:
        """(len(tuple_ids), T, len(pool_ids), K) uint8 array of cached Q_task values."""
        out = np.zeros((len(tuple_ids), self.sessions.T, len(pool_ids), self.K), dtype=np.uint8)
        rows = [r for r, p in enumerate(pool_ids) if int(p) not in self.filler_ids]  # filler rows stay 0
        answers = self._answers([pool_ids[r] for r in rows])
        if not rows:
            return out
        for a, tid in enumerate(tuple_ids):
            for t in range(1, self.sessions.T + 1):
                q = self.scorer.q_task(answers, self.sessions.paired_items(tid, t)).astype(np.uint8)
                out[a, t - 1, rows] = q
        return out

    def log_stats(self, prefix: str = "oracle cost") -> dict[str, int]:
        """Log and return the shortcut / judged / cached / filler counts."""
        st = self.stats()
        logger.info(
            "%s: %d pairs by shortcut, %d judged, %d from the judge cache, %d filler cells (judge cache: %d)",
            prefix, st["shortcut"], st["judged"], st["cached"], st["filler"], len(self.scorer.cache),
        )
        return st
