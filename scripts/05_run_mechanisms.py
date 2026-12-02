#!/usr/bin/env python
# Budget allocation and mechanism runs (paper Sections 4.3 and 5.3, Algorithm 1).
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from privseq.config import add_config_arguments, config_from_args
from privseq.cost.builders import load_assembler, load_cost_builder
from privseq.cost.oracle import mock_judge_respond
from privseq.data.items import read_items
from privseq.data.sessions import CALIBRATION, EVALUATION, SessionTable
from privseq.eval.trajectory import prior_weights
from privseq.io import write_text_atomic
from privseq.layout import add_layout_arguments, layout_from_args, scheme_path_from_args
from privseq.llm.factory import add_backend_arguments, make_client, make_embedder
from privseq.logging_utils import setup_logging
from privseq.lp.allocation import (
    AllocationResult,
    allocate_budgets,
    calibrate,
    default_eps_grid,
    default_floor_grid,
)
from privseq.lp.perturn import distortion_risk
from privseq.lp.posterior import semantic_distance_matrix
from privseq.mechanisms.heuristic import (
    default_redaction_path,
    is_paraphrase_prompt,
    load_redactor,
    mock_paraphrase_respond,
    paraphrase_items,
)
from privseq.mechanisms.sequential import (
    FLOOR_FILE,
    LP_MECHANISMS,
    PASSTHROUGH_MECHANISMS,
    calibration_states_from_trajectories,
    mechanism_budgets,
    mechanism_run_options,
    passthrough_trajectory,
    resolve_floor,
    run_session,
    same_budgets,
    save_trajectory,
    session_json_path,
    stored_budgets,
    trajectory_dir,
)
from privseq.pool.build import read_manifest

logger = logging.getLogger("05_run_mechanisms")

NEEDS_ALLOCATION = ("ours", "uniform_split", "nop_uniform_split", "nop_optimized")
CALIBRATION_SEED = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Budget allocation and mechanism runs (paper Sections 4.3 and 5.3, Algorithm 1).", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument("--run-dir", default=None, help="Run directory. Default: Config.output_path().")
    parser.add_argument(
        "--mechanisms", nargs="+", default=None, help="Mechanisms to run. Default: `mechanisms` from the config."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Release seeds. Default: seeds from the config.")
    parser.add_argument(
        "--max-tuples", type=int, default=None,
        help="Only the first N calibration tuples and the first N evaluation tuples (smoke runs). Default: all.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute allocation.json and rewrite every trajectory, even if the files exist.",
    )
    parser.add_argument(
        "--redaction-terms", default=None,
        help="Extra word list of the redaction baseline (one term per line, '#' comments). "
        "Default: configs/redaction/<domain>.txt.",
    )
    add_backend_arguments(parser)
    return parser.parse_args()


def summarize(values: list[float]) -> dict | None:
    """mean / p50 / p95 / max of a list of seconds (None when empty)."""
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def fmt_seconds(stats: dict | None) -> str:
    if stats is None:
        return "n/a"
    return f"mean {stats['mean'] * 1e3:.1f} ms, p95 {stats['p95'] * 1e3:.1f} ms, max {stats['max'] * 1e3:.1f} ms"


def category_distance(categories: list[str], embedder) -> np.ndarray:
    """Semantic distortion matrix from the category names.

    Names are embedded in readable form, '_' -> ' '
    (e.g. 'infectious disease').
    """
    names = [c.replace("_", " ") for c in categories]
    return semantic_distance_matrix(embedder.embed(names, normalize=False))


def split_sessions(sessions: SessionTable, split: str, max_tuples: int | None) -> list:
    tuple_ids = sessions.tuple_ids(split)
    if max_tuples is not None:
        tuple_ids = tuple_ids[:max_tuples]
    return [s for tid in tuple_ids for s in sessions.tuples[tid]]


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    layout = layout_from_args(args, cfg)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.output_path()
    mechanisms = args.mechanisms or cfg.mechanisms
    seeds = args.seeds or cfg.seeds
    unknown = [m for m in mechanisms if m not in LP_MECHANISMS + PASSTHROUGH_MECHANISMS]
    if unknown:
        raise SystemExit(f"Unknown mechanisms {unknown}")
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.resolved.yaml")
    logger.info("Run directory %s; mechanisms %s; seeds %s", run_dir, mechanisms, seeds)

    # ------------------------------------------------------------ inputs
    sessions = SessionTable.from_file(layout.sessions)
    if sessions.K != cfg.K or sessions.T != cfg.T:
        raise SystemExit(f"sessions.jsonl has K={sessions.K}, T={sessions.T}; config K={cfg.K}, T={cfg.T}")
    items = {it.id: it for it in read_items(layout.labeled_items) if it.id in sessions.all_item_ids()}
    prior = np.asarray(prior_weights(cfg), dtype=np.float64)
    W0 = float(prior.max())

    embedder = make_embedder(args, cfg)
    manifest = read_manifest(layout.pool_manifest(None))
    pool_size = None if manifest.get("pool_size_requested") == cfg.pool_size else cfg.pool_size
    assembler = load_assembler(cfg, layout, embedder, pool_size=pool_size)
    pool_texts = {pid: assembler.text_of(pid) for pid in assembler.pool_ids}
    logger.info("Pool: %d entries (%s), M=%d, quotas %s",
                len(assembler), "full pool" if pool_size is None else f"subset {pool_size}", cfg.M, assembler.quota)

    eval_sessions = split_sessions(sessions, EVALUATION, args.max_tuples)
    judge_model = (cfg.models.judge or cfg.models.generator) if cfg.scoring_mode == "oracle" else None
    shared_generator = "paraphrase" in mechanisms and judge_model is not None and judge_model == cfg.models.generator

    def generator_mock(messages):
        return mock_paraphrase_respond(messages) if is_paraphrase_prompt(messages) else mock_judge_respond(messages)

    judge = None
    if judge_model is not None:
        # one client (one vLLM engine) when the judge is the generator model and paraphrase is listed
        judge = make_client(args, cfg, judge_model, "judge", generator_mock if shared_generator else mock_judge_respond)
    cost_builder = load_cost_builder(cfg, layout, embedder, judge)

    # heuristic baselines: released texts per item id (evaluation sessions only)
    released_by_mech: dict[str, dict[str, str]] = {}
    eval_item_ids = sorted({i for s in eval_sessions for i in s.items})
    if "redaction" in mechanisms:
        extra = Path(args.redaction_terms) if args.redaction_terms else default_redaction_path(cfg.domain)
        redactor = load_redactor(scheme_path_from_args(args, cfg), extra)
        released_by_mech["redaction"] = {i: redactor(items[i].question) for i in eval_item_ids}
        n_changed = sum(1 for i in eval_item_ids if released_by_mech["redaction"][i] != items[i].question)
        logger.info("redaction: %d of %d item stems contain a redacted term", n_changed, len(eval_item_ids))
    if "paraphrase" in mechanisms:
        gen_client = judge if shared_generator else make_client(
            args, cfg, cfg.models.generator, "generator", mock_paraphrase_respond)
        released_by_mech["paraphrase"] = paraphrase_items({i: items[i].question for i in eval_item_ids}, gen_client)
        if not shared_generator:
            gen_client.close()  # free the GPU before the judge is loaded
        logger.info("paraphrase: %d item stems paraphrased with %s", len(eval_item_ids), cfg.models.generator)

    dist = category_distance(sessions.category_names, embedder)
    write_text_atomic(run_dir / "distance.json", json.dumps(
        {"categories": sessions.category_names, "kind": "semantic", "d_max": 1.0, "matrix": dist.tolist()}, indent=1))
    logger.info("Semantic distance matrix (d_max = 1):\n%s", np.array2string(dist, precision=3))

    # floor: the config d_m, or a fraction of the turn-1 ceiling at this prior
    ceiling = distortion_risk(prior, dist)
    d_m = resolve_floor(cfg.d_m, cfg.d_m_ceiling_fraction, ceiling)
    write_text_atomic(run_dir / FLOOR_FILE, json.dumps(
        {"d_m_config": cfg.d_m, "d_m_ceiling_fraction": cfg.d_m_ceiling_fraction, "ceiling": ceiling,
         "d_m_used": d_m}, indent=2))
    logger.info("Floor: ceiling %.4f at the prior; d_m_ceiling_fraction %s; config d_m %g; d_m used %g",
                ceiling, cfg.d_m_ceiling_fraction, cfg.d_m, d_m)
    if d_m > ceiling:
        logger.warning("d_m used %g > ceiling %.4f: every floored session stops at turn 1 (LP infeasible)",
                       d_m, ceiling)

    def run_lp(session, budgets, mechanism, seed):
        return run_session(
            session_id=session.session_id, tuple_id=session.tuple_id, true_secret=session.category_index,
            prior=prior, dist=dist, budgets=budgets, assemble=assembler.assemble, cost_builder=cost_builder,
            pool_texts=pool_texts, release_seed=seed, assembly_seed=cfg.assembly.seed, mechanism=mechanism,
            stop_max_posterior=cfg.lp.stop_max_posterior, **mechanism_run_options(mechanism),
        )

    summary: dict = {"run_dir": str(run_dir), "mechanisms": {}, "calibration": None}

    # ------------------------------------------------------------ calibration + allocation
    allocation = None
    alloc_path = run_dir / "allocation.json"
    cost_tol = cfg.lp.effective_cost_tol()
    if any(m in NEEDS_ALLOCATION for m in mechanisms):
        recompute = args.force or not alloc_path.exists()
        if not recompute:
            allocation = AllocationResult.load_json(alloc_path)
            if allocation.cost_tol is None or not math.isclose(allocation.cost_tol, cost_tol):
                logger.warning("%s was written with cost_tol %s (None: before the tie rule), this run uses %g; "
                               "recomputing the allocation", alloc_path, allocation.cost_tol, cost_tol)
                allocation = None
                recompute = True
            else:
                logger.info("Reusing %s: eps %s, d_m %s", alloc_path, allocation.ours.eps, allocation.ours.d_m)
        if recompute:
            calib_sessions = split_sessions(sessions, CALIBRATION, args.max_tuples)
            if not calib_sessions:
                raise SystemExit("No calibration sessions (sessions.calibration_tuples = 0?); cannot allocate")
            budgets = mechanism_budgets("uniform_split", cfg.T, cfg.eps_total, d_m)
            calib_dir = run_dir / "calibration" / "uniform_split" / f"seed_{CALIBRATION_SEED}"
            start = time.perf_counter()
            calib_trajs = []
            for s in calib_sessions:
                traj = run_lp(s, budgets, "uniform_split", CALIBRATION_SEED)
                traj.meta = {"split": s.split, "category_name": s.category_name, "role": "calibration"}
                save_trajectory(traj, calib_dir)
                calib_trajs.append(traj)
            states = calibration_states_from_trajectories(calib_trajs, dist)
            counts = [len(st) for st in states]
            logger.info("Calibration: %d sessions in %.1fs, states per turn %s",
                        len(calib_trajs), time.perf_counter() - start, counts)
            if min(counts) == 0:
                raise SystemExit(
                    f"Calibration states per turn {counts}: some turn has no answered calibration session "
                    "(every session stopped before it). Lower d_m or use more calibration tuples."
                )
            eps_grid = default_eps_grid(cfg.lp.eps_grid_step)
            floor_grid = default_floor_grid(cfg.K) if cfg.lp.allocate_floors else [d_m]
            start = time.perf_counter()
            calibration = calibrate(states, eps_grid, floor_grid)
            calib_seconds = time.perf_counter() - start
            allocation = allocate_budgets(
                states, eps_total=cfg.eps_total, d_m=d_m, W0=W0, eps_grid=eps_grid,
                eps_grid_step=cfg.lp.eps_grid_step, floor_grid=floor_grid, allocate_floors=cfg.lp.allocate_floors,
                delta=cfg.lp.delta, d_max=1.0, calibration=calibration, cost_tol=cost_tol,
            )
            allocation.save_json(alloc_path)
            logger.info("Wrote %s: ours eps %s d_m %s (bound %.4f); uniform eps %s d_m %s (bound %.4f)",
                        alloc_path, allocation.ours.eps, allocation.ours.d_m, allocation.ours.bound,
                        allocation.uniform.eps, allocation.uniform.d_m, allocation.uniform.bound)
            summary["calibration"] = {"sessions": len(calib_trajs), "states_per_turn": counts,
                                      "calibrate_seconds": calib_seconds}

    # ------------------------------------------------------------ evaluation runs
    logger.info("Evaluation: %d sessions (%d tuples)", len(eval_sessions), len({s.tuple_id for s in eval_sessions}))
    for mech in mechanisms:
        budgets = None
        if mech in LP_MECHANISMS:
            budgets = mechanism_budgets(mech, cfg.T, cfg.eps_total, d_m, allocation=allocation)
        for seed in seeds:
            out_dir = trajectory_dir(run_dir, mech, seed)
            n_run = n_skipped = n_stopped = n_redone = 0
            solve_times: list[float] = []
            latencies: list[float] = []
            for s in eval_sessions:
                json_path = session_json_path(out_dir, s.session_id)
                if json_path.exists() and not args.force:
                    old = None if budgets is None else stored_budgets(json_path)
                    if budgets is None or (old is not None and same_budgets(old, budgets)):
                        n_skipped += 1
                        continue
                    n_redone += 1  # stored with other budgets (or unreadable): run again and overwrite
                if budgets is None:
                    source = released_by_mech.get(mech)
                    texts = [items[i].question if source is None else source[i] for i in s.items]
                    traj = passthrough_trajectory(
                        mech, session_id=s.session_id, tuple_id=s.tuple_id, true_secret=s.category_index,
                        prior=prior, item_texts=texts, item_ids=list(s.items), release_seed=seed,
                    )
                else:
                    traj = run_lp(s, budgets, mech, seed)
                    solve_times += [r.solve_time_seconds for r in traj.turns if r.solve_time_seconds is not None]
                    latencies += [r.latency_seconds for r in traj.turns if r.latency_seconds is not None]
                traj.meta = {"split": s.split, "category_name": s.category_name}
                save_trajectory(traj, out_dir)
                n_run += 1
                n_stopped += int(traj.stopped)
            solve, lat = summarize(solve_times), summarize(latencies)
            logger.info("%s seed %d: %d sessions run, %d skipped (existing), %d redone (budgets changed), "
                        "%d stopped", mech, seed, n_run, n_skipped, n_redone, n_stopped)
            if budgets is not None and n_run:
                logger.info("%s seed %d: LP solve time %s; turn latency %s", mech, seed, fmt_seconds(solve),
                            fmt_seconds(lat))
            summary["mechanisms"].setdefault(mech, {})[f"seed_{seed}"] = {
                "run": n_run, "skipped": n_skipped, "redone": n_redone, "stopped": n_stopped, "solve_time": solve,
                "latency": lat,
            }

    if hasattr(cost_builder, "log_stats"):
        summary["cost"] = cost_builder.log_stats("05 oracle cost")
    if judge is not None:
        judge.close()
    write_text_atomic(run_dir / "run_summary_05.json", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
