# Local integrator and task accuracy (Appendix C.2).
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping, Sequence

from privseq.data.items import QAItem
from privseq.data.mcq import format_options, parse_letter
from privseq.data.sessions import SessionTable
from privseq.eval.trajectory import LOCAL_ONLY, Trajectory, weighted_mean
from privseq.io import sha256_hex
from privseq.llm.client import LLMClient, SamplingParams

# Mechanisms whose external answer is the answer to the released text (05b), not the
# prefilter answer; same tuple as privseq.mechanisms.sequential.TEXT_ANSWER_MECHANISMS.
TEXT_ANSWER_MECHANISMS = ("redaction", "paraphrase")

logger = logging.getLogger(__name__)

# Integrator prompts (options one per line).
INTEGRATOR_TEMPLATE = (
    "A user asked the following multiple-choice question. An assistant was asked a related question and "
    "replied with the text below. Using the question, the options, and the assistant's reply, choose the "
    "correct option. Reply with the letter only.\n"
    "Question: {stem}\n"
    "Options:\n"
    "{options}\n"
    "Assistant reply: {external_answer}\n"
    "Answer:"
)
# local_only: same prompt without the assistant reply block, and the instruction
# "Answer the question. Reply with the letter only."
LOCAL_TEMPLATE = (
    "A user asked the following multiple-choice question. Answer the question. Reply with the letter only.\n"
    "Question: {stem}\n"
    "Options:\n"
    "{options}\n"
    "Answer:"
)
INTEGRATOR_PARAMS = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=16)

REMOTE = "remote"
VARIANTS = (REMOTE, LOCAL_ONLY)


def build_integrator_prompt(item: QAItem, external_answer: str | None) -> str:
    """Integrator prompt; external_answer None gives the local_only prompt."""
    options = format_options(item.options)
    if external_answer is None:
        return LOCAL_TEMPLATE.format(stem=item.question, options=options)
    return INTEGRATOR_TEMPLATE.format(stem=item.question, options=options, external_answer=external_answer)


def variant_of(traj: Trajectory) -> str:
    return LOCAL_ONLY if traj.mechanism == LOCAL_ONLY else REMOTE


@dataclass
class TurnTask:
    session_id: int
    turn: int
    item_id: str
    pool_id: int | None
    prompt: str


def plan_turns(
    traj: Trajectory,
    sessions: SessionTable,
    items: Mapping[str, QAItem],
    pool_answers: Mapping[int, str],
    raw_answers: Mapping[str, str],
    variant: str | None = None,
    text_answers: Mapping[str, str] | None = None,
) -> list[TurnTask]:
    """One integrator prompt per answered turn of a trajectory.

    text_answers: sha256(released text) -> external answer, needed for the
        TEXT_ANSWER_MECHANISMS (scripts/05b_external_answers.py).
    """
    variant = variant or variant_of(traj)
    session = sessions.by_id[traj.session_id]
    if session.category_index != traj.category_index or session.tuple_id != traj.tuple_id:
        raise ValueError(f"trajectory of session {traj.session_id} disagrees with sessions.jsonl")
    T = sessions.T
    tasks: list[TurnTask] = []
    if variant == LOCAL_ONLY:
        for t in range(1, T + 1):
            item = items[session.items[t - 1]]
            tasks.append(TurnTask(traj.session_id, t, item.id, None, build_integrator_prompt(item, None)))
        return tasks
    for rel in traj.released:
        if not 1 <= rel.turn <= T:
            raise ValueError(f"session {traj.session_id}: released turn {rel.turn} outside 1..{T}")
        item = items[session.items[rel.turn - 1]]
        if rel.pool_id is not None:
            answer = pool_answers[rel.pool_id]
        elif traj.mechanism in TEXT_ANSWER_MECHANISMS:
            sha = sha256_hex(rel.text or "")
            if text_answers is None or sha not in text_answers:
                raise KeyError(
                    f"{traj.mechanism} session {traj.session_id} turn {rel.turn}: no external answer for the "
                    "released text (run scripts/05b_external_answers.py)"
                )
            answer = text_answers[sha]
        else:
            answer = raw_answers[item.id]
        tasks.append(TurnTask(traj.session_id, rel.turn, item.id, rel.pool_id, build_integrator_prompt(item, answer)))
    return tasks


def integrate(
    trajectories: Sequence[Trajectory],
    sessions: SessionTable,
    items: Mapping[str, QAItem],
    pool_answers: Mapping[int, str],
    raw_answers: Mapping[str, str],
    client: LLMClient,
    params: SamplingParams = INTEGRATOR_PARAMS,
    variant: str | None = None,
    text_answers: Mapping[str, str] | None = None,
) -> list[dict]:
    """Run the integrator on every answered turn. Returns one record per session."""
    plans = [plan_turns(tr, sessions, items, pool_answers, raw_answers, variant, text_answers) for tr in trajectories]
    flat = [task for plan in plans for task in plan]
    replies = iter(client.generate([task.prompt for task in flat], params))
    records = []
    for tr, plan in zip(trajectories, plans):
        turns = []
        for task in plan:
            reply = next(replies)
            item = items[task.item_id]
            letter = parse_letter(reply, letters=item.options.keys())
            turns.append({
                "turn": task.turn, "item_id": task.item_id, "pool_id": task.pool_id,
                "reply": reply, "letter": letter, "gold_key": item.gold_key, "correct": letter == item.gold_key,
            })
        records.append({
            "session_id": tr.session_id, "tuple_id": tr.tuple_id, "category_index": tr.category_index,
            "mechanism": tr.mechanism, "seed": tr.seed, "variant": variant or variant_of(tr),
            "stop_turn": tr.stop_turn, "n_answered": len(turns),
            "n_correct": sum(1 for x in turns if x["correct"]), "turns": turns,
        })
    return records


def summarize_task(records: Sequence[dict], T: int, weights: Sequence[float] | None = None) -> dict:
    """Task accuracy, answer rate and stop rate (importance-weighted by category if `weights`)."""
    w = [1.0 if weights is None else float(weights[r["category_index"]]) for r in records]
    answered = sum(wi * r["n_answered"] for wi, r in zip(w, records))
    correct = sum(wi * r["n_correct"] for wi, r in zip(w, records))
    stopped = [1.0 if (r["stop_turn"] is not None and r["stop_turn"] <= T) else 0.0 for r in records]
    return {
        "n_sessions": len(records),
        "n_answered_turns": int(sum(r["n_answered"] for r in records)),
        "task_accuracy": correct / answered if answered > 0 else float("nan"),
        "answer_rate": weighted_mean([r["n_answered"] / T for r in records], w),
        "stop_rate": weighted_mean(stopped, w),
        "weighted": weights is not None,
    }
