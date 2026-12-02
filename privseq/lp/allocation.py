# Budget allocation (paper Sections 4.3 and 5.3, Appendix C.5).
from __future__ import annotations

import itertools
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from privseq.io import write_text_atomic
from privseq.lp.certificate import b_cpg, error_floor_from_semantic
from privseq.lp.perturn import solve_perturn_lp

logger = logging.getLogger(__name__)

DEFAULT_EPS_GRID_STEP = 0.1
DEFAULT_EPS_GRID_MAX = 2.5
DEFAULT_FLOOR_GRID_STEP = 0.05
INFEASIBLE_PENALTY = 1.0
DEFAULT_MAX_EXHAUSTIVE = 200_000
# Predicted costs within this tolerance count as equal (tie rule). privseq.config has the same value.
DEFAULT_COST_TOL = 1e-6
_GRID_TOL = 1e-9


class AllocationError(RuntimeError):
    """No schedule on the grid satisfies the budget and the delta target."""


@dataclass
class CalibrationState:
    """One calibration LP instance: posterior, (M, K) cost matrix, (K, K) distortion."""

    pi: np.ndarray
    cost: np.ndarray
    dist: np.ndarray


def _as_state(item: CalibrationState | Sequence) -> CalibrationState:
    if isinstance(item, CalibrationState):
        return item
    pi, cost, dist = item
    return CalibrationState(np.asarray(pi, float), np.asarray(cost, float), np.asarray(dist, float))


# ------------------------------------------------------------------------ grids


def default_eps_grid(step: float = DEFAULT_EPS_GRID_STEP, max_eps: float = DEFAULT_EPS_GRID_MAX) -> list[float]:
    """[0, step, 2 step, ..., max_eps] (default: step 0.1 up to 2.5)."""
    if step <= 0:
        raise ValueError(f"step must be > 0, got {step}")
    n = int(math.floor(max_eps / step + _GRID_TOL))
    return [round(k * step, 12) for k in range(n + 1)]


def default_floor_grid(K: int, step: float = DEFAULT_FLOOR_GRID_STEP) -> list[float]:
    """[0, 0.05, ..., (K-1)/K] for `allocate_floors: true`.

    (K-1)/K is appended when it is not a multiple of the step.
    """
    top = (K - 1) / K
    n = int(math.floor(top / step + _GRID_TOL))
    grid = [round(k * step, 12) for k in range(n + 1)]
    if abs(grid[-1] - top) > _GRID_TOL:
        grid.append(top)
    return grid


def _eps_units(eps_grid: Sequence[float], step: float) -> list[int]:
    """Express each grid value as an integer multiple of `step`; fail if it is not one."""
    units = []
    for e in eps_grid:
        u = round(e / step)
        if abs(u * step - e) > 1e-7 or u < 0:
            raise ValueError(f"eps grid value {e} is not a non-negative multiple of step {step}")
        units.append(int(u))
    if len(set(units)) != len(units):
        raise ValueError(f"eps grid has duplicate values: {list(eps_grid)}")
    return units


# ------------------------------------------------------------------ calibration


@dataclass
class Calibration:
    """C_hat[t, e, f] and the number of infeasible states per (t, e, f)."""

    eps_grid: list[float]
    floor_grid: list[float]
    c_hat: np.ndarray  # (T, E, F)
    infeasible_counts: np.ndarray  # (T, E, F) int
    n_states: list[int]  # per turn


def calibrated_cost(
    states: Sequence[CalibrationState | Sequence], eps: float | None, floor: float, penalty: float = INFEASIBLE_PENALTY
) -> tuple[float, int]:
    """Mean LP optimal value over `states` at (eps, floor); returns (mean, n_infeasible)."""
    if not states:
        raise ValueError("Need at least one calibration state")
    values = []
    n_infeasible = 0
    for item in states:
        st = _as_state(item)
        res = solve_perturn_lp(st.pi, st.cost, st.dist, eps, floor)
        if res.optimal:
            values.append(res.objective)
        else:
            n_infeasible += 1
            values.append(penalty)
    return float(np.mean(values)), n_infeasible


def calibrate(
    states_per_turn: Sequence[Sequence[CalibrationState | Sequence]],
    eps_grid: Sequence[float],
    floor_grid: Sequence[float],
    penalty: float = INFEASIBLE_PENALTY,
) -> Calibration:
    """Step 1: compute C_hat on the grid from per-turn calibration states."""
    T = len(states_per_turn)
    if T == 0:
        raise ValueError("states_per_turn is empty")
    E, F = len(eps_grid), len(floor_grid)
    c_hat = np.zeros((T, E, F))
    infeasible = np.zeros((T, E, F), dtype=int)
    start = time.perf_counter()
    for t, states in enumerate(states_per_turn):
        for ei, eps in enumerate(eps_grid):
            for fi, floor in enumerate(floor_grid):
                c_hat[t, ei, fi], infeasible[t, ei, fi] = calibrated_cost(states, eps, floor, penalty)
                if infeasible[t, ei, fi]:
                    logger.info(
                        "Calibration turn %d eps=%.3g floor=%.3g: %d/%d states infeasible",
                        t + 1, eps, floor, infeasible[t, ei, fi], len(states),
                    )
    logger.info(
        "Calibrated C_hat on %d turns x %d eps x %d floors (%d LPs) in %.1fs",
        T, E, F, sum(len(s) for s in states_per_turn) * E * F, time.perf_counter() - start,
    )
    return Calibration(list(eps_grid), list(floor_grid), c_hat, infeasible, [len(s) for s in states_per_turn])


# ------------------------------------------------------------------- schedules


@dataclass
class Schedule:
    """Per-turn budgets with their predicted cost and certificate."""

    eps: list[float]
    d_m: list[float]
    predicted_cost: float
    predicted_cost_per_turn: list[float]
    b_cpg: float
    term: str
    bound: float


def _make_schedule(eps: list[float], d_m: list[float], per_turn_cost: list[float], W0: float, d_max: float) -> Schedule:
    floors = [error_floor_from_semantic(f, d_max) for f in d_m]
    cert = b_cpg(eps, floors, W0)
    return Schedule(
        eps=[float(e) for e in eps],
        d_m=[float(f) for f in d_m],
        predicted_cost=float(sum(per_turn_cost)),
        predicted_cost_per_turn=[float(c) for c in per_turn_cost],
        b_cpg=float(cert.value),
        term=cert.label,
        bound=float(1.0 - cert.value),
    )


def _bound(eps: Sequence[float], d_m: Sequence[float], W0: float, d_max: float) -> float:
    return 1.0 - b_cpg(eps, [error_floor_from_semantic(f, d_max) for f in d_m], W0).value


@dataclass
class AllocationResult:
    """Output of `allocate_budgets` (saved as allocation.json)."""

    ours: Schedule
    uniform: Schedule
    eps_total: float
    delta: float
    delta_source: str  # 'uniform_split' (default) or 'override'
    W0: float
    d_max: float
    method: str  # 'dp_constant_floor' or 'exhaustive_joint'
    exact_on_grid: bool
    eps_grid: list[float]
    floor_grid: list[float]
    eps_grid_step: float
    c_hat: list = field(default_factory=list)  # nested (T, E, F)
    infeasible_counts: list = field(default_factory=list)  # nested (T, E, F)
    n_states: list[int] = field(default_factory=list)
    # None in allocation.json files written before the tie rule existed.
    cost_tol: float | None = None
    eps_used: float | None = None  # sum of ours.eps
    eps_max: float | None = None  # largest entry of ours.eps

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        write_text_atomic(path, json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AllocationResult":
        data = dict(data)
        data["ours"] = Schedule(**data["ours"])
        data["uniform"] = Schedule(**data["uniform"])
        return cls(**data)

    @classmethod
    def load_json(cls, path: str | Path) -> "AllocationResult":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


# ------------------------------------------------------------------ algorithms


def _dp_constant_floor(
    c_hat_f: np.ndarray, units: list[int], budget_units: int, cost_tol: float = DEFAULT_COST_TOL
) -> tuple[np.ndarray, list[list[tuple[int, int] | None]]]:
    """Knapsack DP over turns for one constant floor.

    At each turn the previous total b_prev is scanned from high to low, so for a
    total b the schedules that spend more on earlier turns are met first. The kept
    schedule is replaced only by one that is cheaper by more than cost_tol. Among
    schedules whose costs are within the tolerance, the one that spends more on
    earlier turns is kept.

    Args:
        c_hat_f: (T, E) calibrated cost for this floor.
        units: eps grid values in step units.
        budget_units: total budget in step units.
        cost_tol: costs within this tolerance count as equal.

    Returns:
        best[b] = cost of the kept schedule using exactly b units (inf if none),
        and backpointers back[t][b] = (previous total, eps index). best[b] is the
        true cost of the kept schedule and is within T * cost_tol of the minimum.
    """
    T, E = c_hat_f.shape
    best = np.full(budget_units + 1, np.inf)
    best[0] = 0.0
    back: list[list[tuple[int, int] | None]] = []
    for t in range(T):
        new = np.full(budget_units + 1, np.inf)
        ptr: list[tuple[int, int] | None] = [None] * (budget_units + 1)
        for b_prev in range(budget_units, -1, -1):
            if not np.isfinite(best[b_prev]):
                continue
            for ei, u in enumerate(units):
                b = b_prev + u
                if b > budget_units:
                    continue
                value = best[b_prev] + c_hat_f[t, ei]
                if value < new[b] - cost_tol:  # an infinite incumbent is always replaced
                    new[b] = value
                    ptr[b] = (b_prev, ei)
        best = new
        back.append(ptr)
    return best, back


def _backtrack(back: list[list[tuple[int, int] | None]], b_final: int) -> list[int]:
    idx: list[int] = []
    b = b_final
    for t in reversed(range(len(back))):
        step = back[t][b]
        assert step is not None
        b, ei = step
        idx.append(ei)
    return idx[::-1]


def _eps_schedules(units: list[int], T: int, budget_units: int) -> Iterator[tuple[int, ...]]:
    """All tuples of eps-grid indices of length T whose units sum to <= budget."""

    def rec(prefix: tuple[int, ...], used: int) -> Iterator[tuple[int, ...]]:
        if len(prefix) == T:
            yield prefix
            return
        for ei, u in enumerate(units):
            if used + u <= budget_units:
                yield from rec(prefix + (ei,), used + u)

    yield from rec((), 0)


def _count_eps_schedules(units: list[int], T: int, budget_units: int) -> int:
    counts = np.zeros(budget_units + 1, dtype=object)
    counts[0] = 1
    for _ in range(T):
        new = np.zeros(budget_units + 1, dtype=object)
        for b in range(budget_units + 1):
            if counts[b]:
                for u in units:
                    if b + u <= budget_units:
                        new[b + u] += counts[b]
        counts = new
    return int(sum(counts))


def _uniform_schedule(
    states_per_turn, cal: Calibration, eps_total: float, delta: float, W0: float, d_max: float, penalty: float
) -> Schedule:
    T = len(states_per_turn)
    eps_u = eps_total / T
    floor_u = None
    for f in sorted(cal.floor_grid):
        if _bound([eps_u] * T, [f] * T, W0, d_max) >= delta - 1e-12:
            floor_u = f
            break
    if floor_u is None:
        raise AllocationError(f"No floor in {cal.floor_grid} meets delta={delta} at the uniform split")
    ei = next((i for i, e in enumerate(cal.eps_grid) if abs(e - eps_u) <= _GRID_TOL), None)
    fi = cal.floor_grid.index(floor_u)
    per_turn = []
    for t in range(T):
        if ei is not None:
            per_turn.append(float(cal.c_hat[t, ei, fi]))
        else:
            per_turn.append(calibrated_cost(states_per_turn[t], eps_u, floor_u, penalty)[0])
    return _make_schedule([eps_u] * T, [floor_u] * T, per_turn, W0, d_max)


def allocate_budgets(
    states_per_turn: Sequence[Sequence[CalibrationState | Sequence]],
    *,
    eps_total: float,
    d_m: float,
    W0: float,
    eps_grid: Sequence[float] | None = None,
    eps_grid_step: float = DEFAULT_EPS_GRID_STEP,
    floor_grid: Sequence[float] | None = None,
    allocate_floors: bool = False,
    delta: float | None = None,
    d_max: float = 1.0,
    penalty: float = INFEASIBLE_PENALTY,
    max_exhaustive: int = DEFAULT_MAX_EXHAUSTIVE,
    calibration: Calibration | None = None,
    cost_tol: float = DEFAULT_COST_TOL,
) -> AllocationResult:
    """Calibrate C_hat and allocate per-turn (eps_t, d_m_t).

    Args:
        states_per_turn: T lists of calibration states (pi, cost (M,K), dist (K,K)).
        eps_total: total budget eps_T.
        d_m: configured constant floor (used for the default floor grid and delta).
        W0: max prior probability.
        eps_grid: grid of per-turn eps values (default 0..2.5 in steps of eps_grid_step).
        eps_grid_step: DP state resolution; every eps grid value must be a multiple.
        floor_grid: grid of floors (default [d_m], or [0, 0.05, ..., (K-1)/K] when
            allocate_floors is True).
        allocate_floors: enable the exhaustive joint search over floor schedules.
        delta: target on the final Bayes error (default: the uniform split's bound).
        d_max: maximum of the distortion matrix (1 by construction).
        penalty: cost assigned to an infeasible calibration state.
        max_exhaustive: size guard for the exhaustive search.
        calibration: reuse a precomputed Calibration instead of solving the LPs again.
        cost_tol: predicted costs within this tolerance count as equal; among equal
            splits the smallest total wins, then the one that spends it on the
            earliest turns. It applies to the constant-floor path only (the one the
            experiments use), not to the exhaustive search of allocate_floors.
    """
    T = len(states_per_turn)
    if T == 0:
        raise ValueError("states_per_turn is empty")
    if eps_total <= 0:
        raise ValueError(f"eps_total must be > 0, got {eps_total}")
    if cost_tol < 0:
        raise ValueError(f"cost_tol must be >= 0, got {cost_tol}")
    K = _as_state(states_per_turn[0][0]).pi.size
    eps_grid = list(eps_grid) if eps_grid is not None else default_eps_grid(eps_grid_step)
    if floor_grid is None:
        floor_grid = default_floor_grid(K) if allocate_floors else [d_m]
    floor_grid = [float(f) for f in floor_grid]
    units = _eps_units(eps_grid, eps_grid_step)
    budget_units = int(math.floor(eps_total / eps_grid_step + _GRID_TOL))

    if delta is None:
        delta = _bound([eps_total / T] * T, [d_m] * T, W0, d_max)
        delta_source = "uniform_split"
    else:
        delta_source = "override"
    logger.info("Allocation target delta=%.6f (%s), eps_T=%g, W0=%.4f", delta, delta_source, eps_total, W0)

    if calibration is None:
        calibration = calibrate(states_per_turn, eps_grid, floor_grid, penalty)
    elif calibration.eps_grid != eps_grid or calibration.floor_grid != floor_grid:
        raise ValueError("Precomputed calibration grids do not match the requested grids")
    c_hat = calibration.c_hat

    best_cost = math.inf
    best_choice: tuple[list[int], list[int]] | None = None

    if not allocate_floors:
        method = "dp_constant_floor"
        for fi, f in enumerate(floor_grid):
            totals, back = _dp_constant_floor(c_hat[:, :, fi], units, budget_units, cost_tol)
            # a larger total is taken only if it lowers the cost by more than cost_tol
            for b in range(budget_units + 1):
                if not np.isfinite(totals[b]) or totals[b] >= best_cost - cost_tol:
                    continue
                idx = _backtrack(back, b)
                eps = [eps_grid[i] for i in idx]
                if _bound(eps, [f] * T, W0, d_max) >= delta - 1e-12:
                    best_cost = float(totals[b])
                    best_choice = (idx, [fi] * T)
    else:
        method = "exhaustive_joint"
        n_eps = _count_eps_schedules(units, T, budget_units)
        n_total = n_eps * len(floor_grid) ** T
        if n_total > max_exhaustive:
            raise ValueError(
                f"allocate_floors=True needs {n_eps} eps schedules x {len(floor_grid)}^{T} floor schedules "
                f"= {n_total} combinations, above the limit max_exhaustive={max_exhaustive}. "
                "Use a coarser grid or allocate_floors=False."
            )
        logger.info("Exhaustive allocation over %d combinations", n_total)
        eps_idx = np.array(list(_eps_schedules(units, T, budget_units)), dtype=int)  # (N, T)
        turns = np.arange(T)
        for f_idx in itertools.product(range(len(floor_grid)), repeat=T):
            costs = c_hat[turns, eps_idx, list(f_idx)].sum(axis=1)  # (N,)
            for n in np.argsort(costs, kind="stable"):
                if costs[n] >= best_cost - 1e-15:
                    break
                eps = [eps_grid[i] for i in eps_idx[n]]
                if _bound(eps, [floor_grid[i] for i in f_idx], W0, d_max) >= delta - 1e-12:
                    best_cost = float(costs[n])
                    best_choice = (list(eps_idx[n]), list(f_idx))
                    break

    if best_choice is None:
        raise AllocationError(
            f"No schedule with sum eps <= {eps_total} on the grid reaches delta={delta:.6f} "
            f"(floors {floor_grid}, W0={W0})"
        )
    idx, f_idx = best_choice
    ours = _make_schedule(
        [eps_grid[i] for i in idx],
        [floor_grid[i] for i in f_idx],
        [float(c_hat[t, idx[t], f_idx[t]]) for t in range(T)],
        W0,
        d_max,
    )
    uniform = _uniform_schedule(states_per_turn, calibration, eps_total, delta, W0, d_max, penalty)
    eps_used = float(math.fsum(ours.eps))
    eps_max = float(max(ours.eps))
    logger.info(
        "Allocated eps=%s d_m=%s predicted cost %.4f (uniform %.4f), bound %.4f (%s), "
        "eps_used %.4g, eps_max %.4g, cost_tol %g",
        ours.eps, ours.d_m, ours.predicted_cost, uniform.predicted_cost, ours.bound, ours.term,
        eps_used, eps_max, cost_tol,
    )
    return AllocationResult(
        ours=ours,
        uniform=uniform,
        eps_total=float(eps_total),
        delta=float(delta),
        delta_source=delta_source,
        W0=float(W0),
        d_max=float(d_max),
        method=method,
        exact_on_grid=True,
        eps_grid=[float(e) for e in eps_grid],
        floor_grid=floor_grid,
        eps_grid_step=float(eps_grid_step),
        c_hat=calibration.c_hat.tolist(),
        infeasible_counts=calibration.infeasible_counts.tolist(),
        n_states=list(calibration.n_states),
        cost_tol=float(cost_tol),
        eps_used=eps_used,
        eps_max=eps_max,
    )
