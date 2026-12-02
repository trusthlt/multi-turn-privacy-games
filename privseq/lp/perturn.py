# Per-turn linear program (paper Section 4.1).
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

logger = logging.getLogger(__name__)

STATUS_OPTIMAL = "optimal"
STATUS_INFEASIBLE = "infeasible"
STATUS_OTHER = "other"

HIGHS_OPTIONS = {"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8}

# Relative slack allowed when checking the DP ratio of the returned table.
DP_RATIO_RTOL = 1e-6
# Columns whose largest entry is below this are solver noise and are zeroed before
# renormalizing (otherwise 1e-14 vs 0 would fail the relative DP check).
COLUMN_NOISE_TOL = 1e-10


class DPViolationError(AssertionError):
    """The post-processed table breaks the eps-DP ratio by more than the allowed slack."""


@dataclass
class PerTurnResult:
    """Outcome of one per-turn LP.

    Attributes:
        status: 'optimal', 'infeasible' or 'other'.
        table: (K, M) selection table p[s, o] (rows sum to 1), None unless optimal.
        x: (M,) distortion slack. When the distortion block is active this is the
            LP's x; when d_m = 0 it is the tight value min_{s_hat} sum_s pi[s]
            p[s,o] dist[s_hat,s] computed from the table. None unless optimal.
        objective: LP optimal value (expected cost), None unless optimal.
        solve_time_seconds: wall clock around the linprog call only.
        message: solver message (useful when status is 'other').
    """

    status: str
    table: np.ndarray | None
    x: np.ndarray | None
    objective: float | None
    solve_time_seconds: float
    message: str = ""

    @property
    def optimal(self) -> bool:
        return self.status == STATUS_OPTIMAL


def distortion_risk(pi: np.ndarray, dist: np.ndarray) -> float:
    """risk(pi) = min_{s_hat} sum_s pi[s] dist[s_hat, s].

    This is the expected distortion of the Bayes-optimal guesser and the largest
    floor d_m for which the per-turn LP is feasible.
    """
    pi = np.asarray(pi, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64)
    return float(np.min(dist @ pi))


def _eps_is_finite(eps: float | None) -> bool:
    return eps is not None and math.isfinite(eps)


def _validate(pi: np.ndarray, cost: np.ndarray, dist: np.ndarray, eps: float | None, d_m: float):
    pi = np.asarray(pi, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64)
    if pi.ndim != 1:
        raise ValueError(f"pi must be 1-D, got shape {pi.shape}")
    K = pi.size
    if cost.ndim != 2 or cost.shape[1] != K or cost.shape[0] < 1:
        raise ValueError(f"cost must be (M, K={K}), got shape {cost.shape}")
    if dist.shape != (K, K):
        raise ValueError(f"dist must be ({K}, {K}), got shape {dist.shape}")
    if eps is not None and (math.isnan(eps) or eps < 0):
        raise ValueError(f"eps must be >= 0, None or inf, got {eps}")
    if d_m < 0 or not math.isfinite(d_m):
        raise ValueError(f"d_m must be finite and >= 0, got {d_m}")
    return pi, cost, dist


def _build_lp(pi: np.ndarray, cost: np.ndarray, dist: np.ndarray, eps: float | None, d_m: float):
    """Build (c, A_ub, b_ub, A_eq, b_eq, n_vars, use_x) in linprog form.

    Variable layout: p[s, o] at index s*M + o, then x[o] at K*M + o (only when
    the distortion block is active).
    """
    M, K = cost.shape
    n_p = K * M
    use_x = d_m > 0
    n_vars = n_p + (M if use_x else 0)

    c = np.zeros(n_vars)
    c[:n_p] = (pi[:, None] * cost.T).ravel()  # pi[s] * cost[o, s] at s*M + o

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    b_ub: list[np.ndarray] = []
    n_rows = 0
    o_idx = np.arange(M)

    if use_x:
        # x[o] - sum_s pi[s] dist[s_hat, s] p[s, o] <= 0, one row per (s_hat, o).
        for s_hat in range(K):
            row_ids = n_rows + o_idx
            for s in range(K):
                coef = pi[s] * dist[s_hat, s]
                if coef != 0.0:
                    rows.append(row_ids)
                    cols.append(s * M + o_idx)
                    vals.append(np.full(M, -coef))
            rows.append(row_ids)
            cols.append(n_p + o_idx)
            vals.append(np.ones(M))
            b_ub.append(np.zeros(M))
            n_rows += M
        # -sum_o x[o] <= -d_m
        rows.append(np.full(M, n_rows))
        cols.append(n_p + o_idx)
        vals.append(-np.ones(M))
        b_ub.append(np.array([-d_m]))
        n_rows += 1

    if _eps_is_finite(eps):
        gamma = math.exp(eps)
        # p[s, o] - gamma p[s', o] <= 0 for every ordered pair s != s' and every o.
        for s in range(K):
            for s2 in range(K):
                if s == s2:
                    continue
                row_ids = n_rows + o_idx
                rows.extend([row_ids, row_ids])
                cols.extend([s * M + o_idx, s2 * M + o_idx])
                vals.extend([np.ones(M), np.full(M, -gamma)])
                b_ub.append(np.zeros(M))
                n_rows += M

    if n_rows:
        A_ub = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_rows, n_vars)
        )
        b_ub_arr = np.concatenate(b_ub)
    else:
        A_ub, b_ub_arr = None, None

    # sum_o p[s, o] = 1 for every s.
    eq_rows = np.repeat(np.arange(K), M)
    eq_cols = np.arange(n_p)
    A_eq = sp.csr_matrix((np.ones(n_p), (eq_rows, eq_cols)), shape=(K, n_vars))
    b_eq = np.ones(K)
    return c, A_ub, b_ub_arr, A_eq, b_eq, n_vars, use_x


def _postprocess_table(raw_p: np.ndarray) -> np.ndarray:
    """Clip negatives, zero noise-only columns, renormalize rows."""
    p = np.clip(raw_p, 0.0, None)
    noise_cols = p.max(axis=0) < COLUMN_NOISE_TOL
    p[:, noise_cols] = 0.0
    sums = p.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise RuntimeError("LP returned a table row with no mass after post-processing")
    return p / sums


def check_dp_ratio(table: np.ndarray, eps: float, rtol: float = DP_RATIO_RTOL) -> float:
    """Raise DPViolationError if max_{s,s',o} p[s,o] / p[s',o] > exp(eps) (1 + rtol).

    Returns the largest observed ratio divided by exp(eps) (<= 1 + rtol on success).
    A positive entry facing a zero entry in the same column is a violation.
    """
    gamma = math.exp(eps)
    col_max = table.max(axis=0)
    col_min = table.min(axis=0)
    positive = col_max > 0
    if np.any(col_min[positive] <= 0):
        raise DPViolationError("Column with both zero and positive entries under finite eps")
    if not np.any(positive):
        return 0.0
    worst = float(np.max(col_max[positive] / col_min[positive]) / gamma)
    if worst > 1.0 + rtol:
        raise DPViolationError(f"DP ratio exceeded: max ratio / exp(eps) = {worst:.9f} (eps={eps})")
    return worst


def solve_perturn_lp(
    pi: np.ndarray,
    cost: np.ndarray,
    dist: np.ndarray,
    eps: float | None,
    d_m: float,
) -> PerTurnResult:
    """Solve the per-turn LP with scipy linprog (HiGHS).

    Args:
        pi: current posterior (K,).
        cost: (M, K) cost matrix, cost[o, s] = c(o, s) in [0, 1].
        dist: (K, K) distortion matrix, dist[s_hat, s].
        eps: per-turn DP budget; None or inf disables the DP constraint.
        d_m: distortion floor; 0 disables the distortion constraint.

    Returns:
        A PerTurnResult. Infeasibility is reported through `status`.
    """
    pi, cost, dist = _validate(pi, cost, dist, eps, d_m)
    M, K = cost.shape
    c, A_ub, b_ub, A_eq, b_eq, n_vars, use_x = _build_lp(pi, cost, dist, eps, d_m)

    def _run(method: str):
        return linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(0, None),
            method=method,
            options=HIGHS_OPTIONS,
        )

    start = time.perf_counter()
    res = _run("highs")
    if res.status not in (0, 2):
        # HiGHS simplex occasionally ends with model status "Unknown" on badly
        # scaled infeasible instances (posterior entries near the 1e-12 floor).
        # One retry with the interior-point solver classifies these correctly.
        logger.info("HiGHS returned status %s (%s); retrying with highs-ipm", res.status, res.message)
        res = _run("highs-ipm")
    elapsed = time.perf_counter() - start

    if res.status == 2:
        logger.debug("Per-turn LP infeasible (K=%d, M=%d, eps=%s, d_m=%s)", K, M, eps, d_m)
        return PerTurnResult(STATUS_INFEASIBLE, None, None, None, elapsed, str(res.message))
    if res.status != 0:
        logger.warning("Per-turn LP ended with status %s: %s", res.status, res.message)
        return PerTurnResult(STATUS_OTHER, None, None, None, elapsed, str(res.message))

    table = _postprocess_table(res.x[: K * M].reshape(K, M))
    if _eps_is_finite(eps):
        check_dp_ratio(table, eps)
    if use_x:
        x = np.clip(res.x[K * M :], 0.0, None)
    else:
        x = np.min(dist @ (pi[:, None] * table), axis=0)
    return PerTurnResult(STATUS_OPTIMAL, table, x, float(res.fun), elapsed, str(res.message))


# Short alias.
perturn_lp = solve_perturn_lp
