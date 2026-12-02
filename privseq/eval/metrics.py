# Formal privacy and cost metrics from runner trajectories.
from __future__ import annotations

import logging
import math
from typing import Any, Sequence

import numpy as np

from privseq.lp.certificate import bound_DT, error_floor_from_semantic, odds_map, session_floor, stopped_bound
from privseq.lp.perturn import distortion_risk
from privseq.mechanisms.sequential import Trajectory, read_floor

logger = logging.getLogger(__name__)

Z_95 = 1.96
FLOOR_TOL = 1e-9

# Per-session quantities that get a weighted mean and a 95% margin.
MEAN_FIELDS = (
    "reid_expected",
    "reid_hit",
    "bayes_error",
    "e_dist",
    "cost_total",
    "cost_per_answered_turn",
    "answer_rate",
    "stopped",
    "floor_satisfied",
)


# Config columns of every per-run table (08_metrics.py metrics.csv, 12_paired_diff.py paired_diff.csv).
CONFIG_COLUMNS = [
    "run_name", "config_hash", "domain", "scoring_mode", "K", "T", "M", "pool_size", "eps_T", "d_m", "d_m_ceiling",
    "W0", "prior_kind",
]


def config_columns(cfg, run_dir, prior: Sequence[float]) -> dict[str, Any]:
    """CONFIG_COLUMNS of a run. d_m is the floor the run used (d_m_used of <run_dir>/floor.json,
    else the config d_m) and d_m_ceiling the turn-1 ceiling from floor.json (None without it)."""
    floor = read_floor(run_dir)
    if floor is None:
        logger.warning("%s/floor.json missing (written by 05_run_mechanisms.py); d_m column = config d_m", run_dir)
    return {
        "run_name": cfg.run_name(), "config_hash": cfg.config_hash(), "domain": cfg.domain,
        "scoring_mode": cfg.scoring_mode, "K": cfg.K, "T": cfg.T, "M": cfg.M, "pool_size": cfg.pool_size,
        "eps_T": cfg.eps_total, "d_m": cfg.d_m if floor is None else floor["d_m_used"],
        "d_m_ceiling": None if floor is None else floor["ceiling"],
        "W0": float(max(prior)), "prior_kind": cfg.prior.kind,
    }


def _floors(budgets, d_max: float, freeze_prior: bool = False) -> tuple[list[float], list[float]]:
    """Per-turn eps and certificate floors; floors are 0 when the LP prior was frozen (see module docstring)."""
    eps = [b.eps for b in budgets]
    if freeze_prior:
        return eps, [0.0] * len(budgets)
    floors = [error_floor_from_semantic(b.d_m, d_max) for b in budgets]
    return eps, floors


def session_metrics(traj: Trajectory, dist_sem: np.ndarray, d_max: float = 1.0) -> dict[str, Any]:
    """Metrics for one trajectory.

    Args:
        traj: trajectory from the runner (or a passthrough trajectory).
        dist_sem: (K, K) semantic distortion matrix used for e_dist.
        d_max: maximum of the LP distortion matrix (floors / d_max are the 0/1
            floors of the certificate; 1 by construction).
    """
    K = traj.K
    weight = K * float(traj.prior[traj.true_secret])
    out: dict[str, Any] = {
        "session_id": traj.session_id,
        "tuple_id": traj.tuple_id,
        "true_secret": traj.true_secret,
        "mechanism": traj.mechanism,
        "weight": weight,
        "n_answered": traj.n_answered,
        "answer_rate": traj.n_answered / traj.T if traj.T else 0.0,
        "stopped": float(traj.stopped),
        "stop_turn": traj.stop_turn,
        "stop_reason": traj.stop_reason,
        "formal": traj.formal,
    }
    if not traj.formal:
        out.update(
            reid_expected=None, reid_hit=None, bayes_error=None, e_dist=None,
            cost_total=None, cost_per_answered_turn=None, floor_satisfied=None,
            floor_violations=0, bound=None, session_floor=None, solve_times=[], latencies=[],
        )
        return out

    pi_final = traj.final_posterior
    reid = float(pi_final.max())
    out["reid_expected"] = reid
    out["reid_hit"] = float(int(np.argmax(pi_final)) == traj.true_secret)
    out["bayes_error"] = 1.0 - reid
    out["e_dist"] = distortion_risk(pi_final, dist_sem)

    costs = [rec.cost_true for rec in traj.turns]
    out["cost_total"] = float(math.fsum(costs))
    out["cost_per_answered_turn"] = out["cost_total"] / len(costs) if costs else None

    violations = 0
    log = logger.info if getattr(traj, "freeze_prior", False) else logger.warning  # expected for nop_*
    for rec in traj.turns:
        if rec.risk < rec.d_m - FLOOR_TOL:
            violations += 1
            log(
                "Floor violated: session %s turn %d risk %.6f < d_m %.6f", traj.session_id, rec.t, rec.risk, rec.d_m
            )
    out["floor_violations"] = violations
    out["floor_satisfied"] = float(violations == 0)

    eps, floors = _floors(traj.budgets, d_max, getattr(traj, "freeze_prior", False))
    W0 = float(max(traj.prior))
    if traj.stopped:
        out["bound"] = stopped_bound(eps, floors, W0, traj.n_answered)
    else:
        out["bound"] = bound_DT(eps, floors, W0)
    n = traj.n_answered
    out["session_floor"] = (1.0 - W0) if n == 0 else session_floor(eps[n - 1], floors[n - 1])
    out["solve_times"] = [rec.solve_time_seconds for rec in traj.turns]
    out["latencies"] = [rec.latency_seconds for rec in traj.turns]
    return out


def weighted_mean_and_margin(values: Sequence[float], weights: Sequence[float]) -> tuple[float, float]:
    """Self-normalized weighted mean and its 95% margin 1.96 * SE.

    SE^2 = n / (n - 1) * sum_i w_i^2 (x_i - m)^2 / (sum_i w_i)^2, which equals
    std(x, ddof=1)^2 / n when all weights are 1. A single value has margin 0.
    """
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = x.size
    if n == 0:
        raise ValueError("No values")
    total = w.sum()
    if total <= 0:
        raise ValueError("Weights must have a positive sum")
    mean = float(np.dot(w, x) / total)
    if n == 1:
        return mean, 0.0
    se = math.sqrt(n / (n - 1) * float(np.sum(w**2 * (x - mean) ** 2))) / total
    return mean, Z_95 * se


def _percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def aggregate_metrics(
    trajs: Sequence[Trajectory], dist_sem: np.ndarray, d_max: float = 1.0
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Aggregate metrics for one mechanism (and one seed).

    Returns:
        (aggregate dict, list of per-session dicts). For each field in MEAN_FIELDS
        the aggregate has `<field>` (weighted mean, None if no session has a value)
        and `<field>_margin`.
    """
    if not trajs:
        raise ValueError("No trajectories")
    mechanisms = {tr.mechanism for tr in trajs}
    if len(mechanisms) != 1:
        raise ValueError(f"aggregate_metrics expects one mechanism, got {sorted(mechanisms)}")
    priors = {tuple(tr.prior) for tr in trajs}
    if len(priors) != 1:
        raise ValueError("All trajectories must share the same prior")
    prior = list(next(iter(priors)))
    W0 = float(max(prior))

    rows = [session_metrics(tr, dist_sem, d_max) for tr in trajs]
    agg: dict[str, Any] = {
        "mechanism": next(iter(mechanisms)),
        "n_sessions": len(rows),
        "W0": W0,
        "prior": prior,
        "formal": all(tr.formal for tr in trajs),
    }
    for name in MEAN_FIELDS:
        pairs = [(r[name], r["weight"]) for r in rows if r[name] is not None]
        if pairs:
            mean, margin = weighted_mean_and_margin([p[0] for p in pairs], [p[1] for p in pairs])
        else:
            mean, margin = None, None
        agg[name] = mean
        agg[f"{name}_margin"] = margin
    agg["stop_rate"] = agg["stopped"]
    agg["stop_rate_margin"] = agg["stopped_margin"]
    agg["n_stopped"] = int(sum(1 for tr in trajs if tr.stopped))
    agg["floor_violations"] = int(sum(r["floor_violations"] for r in rows))

    solve_times = [s for r in rows for s in r["solve_times"] if s is not None]
    latencies = [s for r in rows for s in r["latencies"] if s is not None]
    agg["solve_time_mean"] = float(np.mean(solve_times)) if solve_times else None
    agg["solve_time_p95"] = _percentile(solve_times, 95)
    agg["latency_mean"] = float(np.mean(latencies)) if latencies else None
    agg["latency_p95"] = _percentile(latencies, 95)
    agg["n_lp_turns"] = len(solve_times)

    formal = [tr for tr in trajs if tr.formal]
    if formal:
        budget_sets = {tuple((b.eps, b.d_m) for b in tr.budgets) for tr in formal}
        if len(budget_sets) != 1:
            logger.warning("Trajectories of %s use %d different budget sets", agg["mechanism"], len(budget_sets))
        eps, floors = _floors(formal[0].budgets, d_max, getattr(formal[0], "freeze_prior", False))
        agg["bound_unstopped"] = bound_DT(eps, floors, W0)
        agg["bound_guaranteed"] = float(min(r["bound"] for r in rows if r["bound"] is not None))
        agg["bound_session"] = float(min(r["session_floor"] for r in rows if r["session_floor"] is not None))
        agg["bayes_error_min"] = float(min(r["bayes_error"] for r in rows if r["bayes_error"] is not None))
        total_eps = math.fsum(eps)
        gamma = math.inf if math.isinf(total_eps) else math.exp(total_eps)
        agg["dp_term"] = 1.0 - odds_map(gamma, W0)  # 1 - g_{Gamma_{1:T}}(W0)
        agg["eps_used"] = None if math.isinf(total_eps) else float(total_eps)
        agg["eps_max"] = None if any(math.isinf(e) for e in eps) else float(max(eps))
        agg["bound_every_session"] = float(max(agg["dp_term"], agg["bound_session"]))
        agg["eps"] = [None if math.isinf(e) else e for e in eps]
        agg["d_m"] = [b.d_m for b in formal[0].budgets]
    else:
        agg.update(bound_unstopped=None, bound_guaranteed=None, bound_session=None, bayes_error_min=None,
                   dp_term=None, eps=None, d_m=None, eps_used=None, eps_max=None, bound_every_session=None)

    # Per-session rows without the raw timing lists (they are summarized above).
    session_rows = [{k: v for k, v in r.items() if k not in ("solve_times", "latencies")} for r in rows]
    return agg, session_rows
