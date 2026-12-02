# Load the cost builder of the configured scoring mode from the frozen artifacts.
from __future__ import annotations

import logging
from typing import Callable, Sequence

import numpy as np

from privseq.config import Config
from privseq.cost.oracle import OracleCostBuilder, OracleScorer
from privseq.cost.public_reference import PublicReferenceCostBuilder, load_reference_answers
from privseq.data.items import read_items
from privseq.data.sessions import SessionTable
from privseq.layout import DataLayout
from privseq.llm.client import LLMClient
from privseq.llm.embed import Embedder
from privseq.pool.assemble import CandidateAssembler
from privseq.pool.build import FILLER, read_pool
from privseq.pool.cache_answers import load_pool_answers

logger = logging.getLogger(__name__)

CostBuilder = Callable[[Sequence[int], int, int], np.ndarray]


def load_cost_builder(
    cfg: Config, layout: DataLayout, embedder: Embedder | None, judge: LLMClient | None = None
) -> CostBuilder:
    """OracleCostBuilder or PublicReferenceCostBuilder according to cfg.scoring_mode.

    For the oracle, `judge` given means lazy scoring: only the candidates the
    runner assembles are judged, and new judgments are appended to
    cost/oracle_judgments.jsonl. `judge` None means cache-only: a judgment
    missing from that file raises KeyError (run 04_cost_tables.py first).
    The embedding shortcut (cfg.cost.judge_shortcut_cos, disabled at -1) needs
    `embedder`; filler entries of the full pool get Q = 0 without any call.
    """
    pool_answers = load_pool_answers(layout.pool_answers)
    if cfg.scoring_mode == "oracle":
        sessions = SessionTable.from_file(layout.sessions)
        items = {it.id: it for it in read_items(layout.labeled_items) if it.id in sessions.all_item_ids()}
        shortcut = oracle_shortcut(cfg)
        if shortcut is not None and embedder is None:
            raise ValueError("cost.judge_shortcut_cos is set but no embedder was given (or set it to -1)")
        scorer = OracleScorer(items, judge, layout.judge_cache, embedder, cfg.cost.sim_weight, shortcut_cos=shortcut)
        filler_ids = [e.pool_id for e in read_pool(layout.pool_file(None)) if e.kind == FILLER]
        return OracleCostBuilder(scorer, sessions, pool_answers, filler_ids=filler_ids)
    if cfg.scoring_mode == "public_reference":
        if layout.reference_q_raw.exists():
            return PublicReferenceCostBuilder.from_npz(layout.reference_q_raw)
        if embedder is None:
            raise ValueError("public_reference without a saved q_pub_raw.npz needs an embedder")
        refs = load_reference_answers(layout.reference_answers, cfg.K)
        return PublicReferenceCostBuilder.from_answers(pool_answers, refs, embedder)
    raise ValueError(f"Unknown scoring_mode {cfg.scoring_mode!r}")


def oracle_shortcut(cfg: Config) -> float | None:
    """The judge shortcut threshold, or None when disabled (cost.judge_shortcut_cos <= -1)."""
    value = cfg.cost.judge_shortcut_cos
    return None if value <= -1.0 else float(value)


def load_assembler(
    cfg: Config, layout: DataLayout, embedder: Embedder | None, pool_size: int | None = None
) -> CandidateAssembler:
    """Assembler over the full pool (pool_size None or equal to the full size) or a frozen subset."""
    full = None if pool_size is None else pool_size
    path = layout.pool_file(None)
    if full is not None and layout.pool_file(full).exists():
        path = layout.pool_file(full)
    elif full is not None:
        from privseq.pool.build import read_manifest

        n_full = read_manifest(layout.pool_manifest(None))["counts"]["final"]["total"]
        if full != n_full:
            raise FileNotFoundError(f"No frozen pool of size {full} in {layout.pool_dir}")
    return CandidateAssembler.from_files(path, layout.pool_embeddings, embedder, cfg.M)
