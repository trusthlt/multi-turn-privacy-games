#!/usr/bin/env python
# Proof of concept: runs the sequential LP mechanism end to end on a small example (toy bundle, or your own model with --llm).
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import yaml

from privseq.eval.metrics import aggregate_metrics
from privseq.lp.allocation import AllocationError, allocate_budgets
from privseq.lp.perturn import distortion_risk
from privseq.lp.posterior import discrete_distance_matrix
from privseq.mechanisms.sequential import (
    LP_MECHANISMS, calibration_states_from_trajectories, mechanism_budgets, mechanism_run_options,
    resolve_floor, run_session, save_trajectory, trajectory_dir,
)

HERE = Path(__file__).resolve().parent
KEYS = ("K", "T", "M", "eps_total", "d_m_fraction", "mechanisms", "calibration_sessions", "seed", "trace",
        "out_dir", "bundle", "sample", "public_pool", "reference_questions", "categories", "backend", "base_url",
        "api_key_env", "model", "embedder", "device", "cache_dir", "request_timeout")
BOUND_TOL = 1e-9


def die(message: str) -> None:
    raise SystemExit(f"poc: {message}")


def load_settings(path: Path) -> dict:
    if not path.exists():
        die(f"config file {path} not found")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = sorted(set(cfg) - set(KEYS))
    if unknown:
        die(f"unknown setting(s) {unknown} in {path}")
    for key in KEYS:
        value = os.environ.get("PRIVSEQ_" + key.upper())
        if value is not None:
            cfg[key] = yaml.safe_load(value) if value.strip() else None
    cfg["_dir"] = path.resolve().parent
    return cfg


def need(cfg: dict, key: str):
    if cfg.get(key) in (None, ""):
        die(f"missing setting '{key}' (set it in the config file or as PRIVSEQ_{key.upper()})")
    return cfg[key]


def in_path(cfg: dict, key: str) -> Path:
    path = cfg["_dir"] / need(cfg, key)
    if not path.exists():
        die(f"{key}: file {path} not found")
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pool_kind(row: dict) -> str:
    if row.get("kind") not in ("rewrite", "generic", "distant", "filler"):
        die(f"pool entry {row.get('text')!r}: kind must be rewrite, generic, distant or filler")
    return row["kind"]


# ------------------------------------------------------------------ mode A


def toy_inputs(cfg: dict) -> dict:
    """Toy bundle. Cost rule from the tags; seeded random candidate draw from public data only."""
    bundle = json.loads(in_path(cfg, "bundle").read_text(encoding="utf-8"))
    cats, pool, rule = bundle["categories"], bundle["pool"], bundle["cost_rule"]
    M = int(cfg["M"])

    def rule_cost(row: dict, cat: str) -> float:
        if pool_kind(row) == "rewrite" and row.get("topic") == cat:
            return rule["match"]
        return rule["generic"] if row["kind"] == "generic" else rule["other"]

    cost = np.array([[rule_cost(row, c) for c in cats] for row in pool])  # (P, K)
    texts = [row["text"] for row in pool]

    def assemble(t: int, history: list[str], rng: np.random.Generator) -> list[int]:
        released = {h.casefold() for h in history}
        free = [i for i, text in enumerate(texts) if text.casefold() not in released]
        if len(free) < M:
            die(f"turn {t}: only {len(free)} unreleased pool entries for M={M}")
        return [int(i) for i in rng.choice(free, size=M, replace=False)]

    return {
        "label": "mode A: toy bundle, no LLM", "categories": cats, "sessions": bundle["sessions"],
        "texts": dict(enumerate(texts)), "kinds": [row["kind"] for row in pool], "assemble": assemble,
        "cost_builder": lambda ids, tuple_id, t: cost[list(ids)], "dist": discrete_distance_matrix(len(cats)),
        "dist_name": "0/1 distance",
    }


# ------------------------------------------------------------------ mode B


def make_backend(cfg: dict):
    from privseq.llm.client import MockBackend, VLLMBackend

    backend = need(cfg, "backend")
    if backend == "mock":  # echoes the question, so similar questions get similar answers
        return MockBackend(cfg.get("model") or "mock-model", respond=lambda m: "Answer to: " + m[-1]["content"])
    if backend == "vllm":
        return VLLMBackend(model_name=need(cfg, "model"))
    if backend == "openai":
        from privseq.llm.openai_backend import OpenAICompatBackend

        try:
            return OpenAICompatBackend(need(cfg, "model"), need(cfg, "base_url"), cfg.get("api_key_env"),
                                       timeout=float(cfg.get("request_timeout") or 60))
        except ValueError as err:
            die(str(err))
    die(f"backend must be openai, vllm or mock, got {backend!r}")


def llm_inputs(cfg: dict) -> dict:
    """User sample, public pool and references; real assembler and public-reference cost."""
    from privseq.cost.public_reference import PublicReferenceCostBuilder
    from privseq.llm.client import LLMClient
    from privseq.llm.embed import Embedder
    from privseq.llm.factory import hash_encoder
    from privseq.lp.posterior import semantic_distance_matrix
    from privseq.pool.assemble import CandidateAssembler
    from privseq.pool.build import PoolEntry
    from privseq.pool.cache_answers import external_answers

    sessions = read_jsonl(in_path(cfg, "sample"))
    cats = cfg.get("categories") or list(dict.fromkeys(s["category"] for s in sessions))
    pool = read_jsonl(in_path(cfg, "public_pool"))
    refs = read_jsonl(in_path(cfg, "reference_questions"))
    entries = [PoolEntry(pool_id=i, text=r["text"], kind="rewrite" if pool_kind(r) == "generic" else r["kind"],
                         seed_id=None, seed_category=r.get("topic"), embedding_index=i, generic=r["kind"] == "generic")
               for i, r in enumerate(pool)]
    ref_texts = [[r["text"] for r in refs if r["category"] == c] for c in cats]
    if not all(ref_texts):
        die("reference_questions: every category needs at least one reference question")

    cache = Path(need(cfg, "cache_dir"))
    backend = make_backend(cfg)
    client = LLMClient(backend, cache_dir=cache / "mock" if cfg["backend"] == "mock" else cache)
    name = need(cfg, "embedder")
    if name == "hash":
        embedder = Embedder("hash", cache_dir=cache, encoder=hash_encoder())
    else:
        embedder = Embedder(name, cache_dir=cache, device=cfg.get("device") or "cpu")
    try:
        pool_answers = external_answers([e.text for e in entries], client)
        ref_answers = external_answers([t for group in ref_texts for t in group], client)
    except RuntimeError as err:
        die(str(err))
    finally:
        client.close()
    it = iter(ref_answers)
    cost_builder = PublicReferenceCostBuilder.from_answers(
        dict(enumerate(pool_answers)), [[next(it) for _ in group] for group in ref_texts], embedder)
    try:
        assembler = CandidateAssembler(entries, embedder.embed([e.text for e in entries]), embedder, int(cfg["M"]))
    except ValueError as err:
        die(f"public_pool: {err}")
    dist = semantic_distance_matrix(embedder.embed([c.replace("_", " ") for c in cats], normalize=False))
    return {
        "label": f"mode B: backend {cfg['backend']}, embedder {name}", "categories": cats, "sessions": sessions,
        "texts": {e.pool_id: e.text for e in entries}, "kinds": [r["kind"] for r in pool],
        "assemble": assembler.assemble, "cost_builder": cost_builder, "dist": dist, "dist_name": "semantic distance",
    }


# ------------------------------------------------------------------ run


def main() -> None:
    parser = argparse.ArgumentParser(description="Proof of concept: runs the sequential LP mechanism end to end on a small example (toy bundle, or your own model with --llm).", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", action="store_true", help="mode B: use your own model (see poc.yaml)")
    parser.add_argument("--config", type=Path, default=HERE / "poc.yaml", help="settings file (default: poc/poc.yaml)")
    parser.add_argument("--log-level", default="WARNING", help="library log level (default: WARNING)")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    cfg = load_settings(args.config)
    T, M, eps_total, seed = int(need(cfg, "T")), int(need(cfg, "M")), float(need(cfg, "eps_total")), int(cfg.get("seed") or 0)
    mechanisms = list(need(cfg, "mechanisms"))
    bad = [m for m in mechanisms if m not in LP_MECHANISMS]
    if bad:
        die(f"mechanisms {bad} are not LP mechanisms; choose from {list(LP_MECHANISMS)}")

    data = llm_inputs(cfg) if args.llm else toy_inputs(cfg)
    cats, dist = data["categories"], data["dist"]
    K = len(cats)
    if cfg.get("K") is not None and int(cfg["K"]) != K:
        die(f"K={cfg['K']} but the inputs have {K} categories {cats}")
    prior = np.full(K, 1.0 / K)
    W0 = float(prior.max())
    ceiling = distortion_risk(prior, dist)
    d_m = resolve_floor(0.0, float(need(cfg, "d_m_fraction")), ceiling)
    sessions = []
    for s in data["sessions"]:
        if s["category"] not in cats:
            die(f"session {s['session_id']}: category {s['category']!r} is not in {cats}")
        if args.llm and len(s.get("turns", [])) < T:
            die(f"session {s['session_id']} has fewer than T={T} turns")
        sessions.append(dict(s, index=cats.index(s["category"])))
    n_cal = int(cfg.get("calibration_sessions") or 0)
    calib, evals = sessions[:n_cal], sessions[n_cal:]
    if not evals:
        die(f"no evaluation sessions left after the first {n_cal} calibration sessions")

    def run(s: dict, budgets, mech: str):
        return run_session(
            session_id=s["session_id"], tuple_id=0, true_secret=s["index"], prior=prior, dist=dist, budgets=budgets,
            assemble=data["assemble"], cost_builder=data["cost_builder"], pool_texts=data["texts"],
            release_seed=seed, assembly_seed=seed, mechanism=mech, **mechanism_run_options(mech))

    print(f"privseq proof of concept  ({data['label']})")
    print(f"K={K}  T={T}  M={M}  eps_total={eps_total:.2f}  floor d_m={d_m:.2f} "
          f"({cfg['d_m_fraction']:.2f} x ceiling {ceiling:.2f})  prior=uniform  {data['dist_name']}")
    allocation = None
    if any(m in ("ours", "nop_optimized") for m in mechanisms):
        if not calib:
            die("'ours' needs calibration sessions (calibration_sessions > 0)")
        cal = [run(s, mechanism_budgets("uniform_split", T, eps_total, d_m), "uniform_split") for s in calib]
        states = calibration_states_from_trajectories(cal, dist)
        if min(len(st) for st in states) == 0:
            die(f"calibration states per turn {[len(st) for st in states]}: every calibration session stopped "
                "before some turn. Add calibration sessions or lower d_m_fraction.")
        try:
            allocation = allocate_budgets(states, eps_total=eps_total, d_m=d_m, W0=W0)
        except AllocationError as err:
            die(f"budget allocation failed: {err}")
        print(f"allocation for ours ({len(calib)} calibration sessions): eps per turn "
              f"{[round(e, 2) for e in allocation.ours.eps]}, floors {allocation.ours.d_m}, "
              f"certified bound {allocation.ours.bound:.3f}")

    out_dir = Path(need(cfg, "out_dir"))
    results, summary = {}, {"settings": {k: cfg.get(k) for k in KEYS}, "categories": cats, "d_m": d_m,
                            "ceiling": ceiling, "allocation": allocation.to_dict() if allocation else None}
    for mech in mechanisms:
        budgets = mechanism_budgets(mech, T, eps_total, d_m, allocation=allocation)
        trajs = [run(s, budgets, mech) for s in evals]
        agg, rows = aggregate_metrics(trajs, dist)
        holds = [r["bayes_error"] >= agg["bound_every_session"] - BOUND_TOL for r in rows]
        results[mech] = (trajs, agg, rows, holds)
        for tr in trajs:
            save_trajectory(tr, trajectory_dir(out_dir, mech, seed))
        summary[mech] = {"aggregate": agg, "sessions": rows, "bound_holds": holds}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")

    trace = cfg.get("trace") or mechanisms[0]
    if trace in results:
        trajs, agg, rows, holds = results[trace]
        for s, tr, row, ok in zip(evals, trajs, rows, holds):
            print(f"\nsession {s['session_id']}  true category: {s['category']}   mechanism: {trace}")
            if s.get("turns"):
                print("  private turns (shown here only, the mechanism never reads them):")
                for k, turn in enumerate(s["turns"][:T]):
                    print(f"    {k + 1}. {turn[:76]!r}")
            for k, rec in enumerate(tr.turns):
                text = data["texts"][rec.released_id]
                print(f"  turn {rec.t}  released [{data['kinds'][rec.released_id]}]  {text[:60]!r:64}"
                      f"max posterior {max(tr.posteriors[k + 1]):.2f}")
            if tr.stopped:
                print(f"  turn {tr.stop_turn}  stopped ({tr.stop_reason})")
            guess = int(np.argmax(tr.final_posterior))
            print(f"  final: adversary guess {cats[guess]} ({'hit' if guess == s['index'] else 'miss'}), "
                  f"Bayes error {row['bayes_error']:.2f}, E[dist] {row['e_dist']:.2f}, "
                  f"session bound {agg['bound_every_session']:.2f}  "
                  f"{'OK' if ok else 'VIOLATED'}")

    n = len(evals)
    print(f"\nsummary over {n} evaluation sessions (uniform prior, seed {seed})")
    print(f"{'mechanism':16} {'Re-id':>5} {'hit':>5} {'Bayes err':>12} {'E[dist]':>7} {'cost/turn':>9} "
          f"{'Thm1':>5} {'session bound':>13} {'stopped':>7} {'holds':>6}")
    for mech, (trajs, agg, rows, holds) in results.items():
        cost = agg["cost_per_answered_turn"]
        err = f"{agg['bayes_error']:.2f}+-{agg['bayes_error_margin']:.2f}"
        print(f"{mech:16} {agg['reid_expected']:5.2f} {agg['reid_hit']:5.2f} {err:>12} {agg['e_dist']:7.2f} "
              f"{'-' if cost is None else f'{cost:.2f}':>9} {agg['bound_guaranteed']:5.2f} "
              f"{agg['bound_every_session']:13.2f} {agg['n_stopped']:>4}/{n:<2} {sum(holds):>3}/{n:<2}")
    failed = [m for m, r in results.items() if not all(r[3])]
    print("Thm1: certified lower bound on the EXPECTED Bayes error (compare with the mean +- 95% margin).\n"
          "session bound: lower bound that holds for every single session. 'holds' counts the sessions that meet it.")
    print("All per-session bounds hold." if not failed else f"Per-session bound VIOLATED for {failed}.")
    print(f"Trajectories and summary.json written to {out_dir}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
