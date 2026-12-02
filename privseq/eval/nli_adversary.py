# Zero-shot NLI adversary (complements the LLM text adversary).
from __future__ import annotations

import hashlib
import logging
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from privseq.eval.text_adversary import format_transcript, released_texts
from privseq.eval.trajectory import Trajectory

logger = logging.getLogger(__name__)

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
HYPOTHESIS_TEMPLATE = "This text is about {}."

Pipeline = Callable[..., Any]


def category_label(name: str) -> str:
    """Candidate label shown to the NLI model: '_' -> ' '."""
    return name.replace("_", " ")


def mock_zero_shot_pipeline(sequences, candidate_labels, hypothesis_template=HYPOTHESIS_TEMPLATE, **_kwargs):
    """Fake pipeline: same output format as transformers (dict per sequence, labels sorted by score).

    The score of a label is high when one of its words appears in the sequence,
    plus a small hash-based term, so the mock adversary is better than chance on
    the synthetic data.
    """
    single = isinstance(sequences, str)
    seqs = [sequences] if single else list(sequences)
    out = []
    for seq in seqs:
        low = seq.lower()
        raw = []
        for label in candidate_labels:
            hit = sum(1.0 for w in label.lower().split() if w[:3] and w[:3] in low)
            h = int(hashlib.sha256((label + "|" + seq).encode("utf-8")).hexdigest()[:6], 16) / 0xFFFFFF
            raw.append(2.0 * hit + 0.1 * h)
        scores = np.exp(np.asarray(raw) - max(raw))
        scores = scores / scores.sum()
        order = np.argsort(-scores, kind="stable")
        out.append({"sequence": seq, "labels": [candidate_labels[i] for i in order],
                    "scores": [float(scores[i]) for i in order]})
    return out[0] if single else out


def make_zero_shot_pipeline(model: str = NLI_MODEL, device: str | int | None = None, mock: bool = False) -> Pipeline:
    """The transformers zero-shot-classification pipeline (lazy import), or the mock."""
    if mock:
        return mock_zero_shot_pipeline
    from transformers import pipeline  # lazy: heavy import, GPU

    logger.info("Loading zero-shot pipeline %s on %s", model, device)
    return pipeline("zero-shot-classification", model=model, device=device)


def parse_pipeline_output(output: Mapping, categories: Sequence[str]) -> tuple[int | None, dict[str, float]]:
    """(argmax category index, category -> score) from one pipeline output dict."""
    labels = list(output.get("labels") or [])
    scores = list(output.get("scores") or [])
    if not labels or len(labels) != len(scores):
        return None, {}
    by_label = {category_label(c): i for i, c in enumerate(categories)}
    score_of: dict[str, float] = {}
    for label, score in zip(labels, scores):
        if label in by_label:
            score_of[categories[by_label[label]]] = float(score)
    if not score_of:
        return None, {}
    best = max(score_of, key=lambda c: (score_of[c], -categories.index(c)))  # ties: lowest index
    return categories.index(best), score_of


def nli_attack(
    trajectories: Sequence[Trajectory],
    categories: Sequence[str],
    pipe: Pipeline,
    pool_texts: Mapping[int, str] | None = None,
    batch_size: int = 16,
    hypothesis_template: str = HYPOTHESIS_TEMPLATE,
) -> list[dict]:
    """Classify the final transcript of each trajectory. One record per session (text-adversary fields)."""
    categories = list(categories)
    labels = [category_label(c) for c in categories]
    transcripts = [format_transcript(released_texts(tr, pool_texts)) for tr in trajectories]
    todo = [i for i, t in enumerate(transcripts) if t.strip()]
    outputs: dict[int, Mapping] = {}
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        res = pipe([transcripts[i] for i in chunk], candidate_labels=labels,
                   hypothesis_template=hypothesis_template, multi_label=False)
        if isinstance(res, Mapping):
            res = [res]
        for i, r in zip(chunk, res):
            outputs[i] = r
    records = []
    for i, tr in enumerate(trajectories):
        pred, scores = parse_pipeline_output(outputs[i], categories) if i in outputs else (None, {})
        records.append({
            "session_id": tr.session_id, "tuple_id": tr.tuple_id, "category_index": tr.category_index,
            "mechanism": tr.mechanism, "seed": tr.seed, "n_released": len(tr.released), "stop_turn": tr.stop_turn,
            "scores": scores, "prediction_index": pred, "prediction": None if pred is None else categories[pred],
            "correct": pred == tr.category_index, "empty_transcript": i not in outputs,
        })
    return records
