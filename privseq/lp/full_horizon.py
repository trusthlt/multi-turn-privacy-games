# Full-horizon LP over joint release sequences and the exact cost of the sequential LP (paper: Full-Horizon LP).
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np

from privseq.lp.perturn import STATUS_OPTIMAL, solve_perturn_lp
from privseq.lp.posterior import POSTERIOR_FLOOR, bayes_update, discrete_distance_matrix


@dataclass
class FullHorizonResult:
    """Outcome of the full-horizon LP.

    Attributes:
        status: 'optimal', 'infeasible' or 'other' (as in PerTurnResult).
        table: (K, N) joint table r[s, z] over the N = M_1 * ... * M_T sequences, None unless optimal.
        objective: optimal expected cumulative cost, None unless optimal.
        shape: (M_1, ..., M_T); sequence z is np.unravel_index(z, shape), last turn fastest.
        solve_time_seconds: wall clock around the linprog call only.
        message: solver message.
    """

    status: str
    table: np.ndarray | None
    objective: float | None
    shape: tuple[int, ...]
    solve_time_seconds: float
    message: str = ""

    @property
    def optimal(self) -> bool:
        return self.status == STATUS_OPTIMAL

    @property
    def sequences(self) -> np.ndarray:
        """(N, T) array of candidate indices, row z is the release sequence o_{1:T} of column z."""
        return np.stack(np.unravel_index(np.arange(int(np.prod(self.shape))), self.shape), axis=1)


class SequentialExact(NamedTuple):
    """Exact expected cumulative cost and final Bayes error of the sequential LP."""

    cost: float
    bayes_error: float
    n_lp: int


def _as_costs(costs: Sequence[np.ndarray], K: int) -> list[np.ndarray]:
    out = [np.asarray(c, dtype=np.float64) for c in costs]
    if not out:
        raise ValueError("costs must hold at least one turn")
    for t, c in enumerate(out):
        if c.ndim != 2 or c.shape[1] != K or c.shape[0] < 1:
            raise ValueError(f"costs[{t}] must be (M_t, K={K}), got shape {c.shape}")
    return out


def sequence_costs(costs: Sequence[np.ndarray]) -> np.ndarray:
    """(N, K) matrix of sum_t c_t(o_t, s) for every sequence o_{1:T}, in unravel_index order."""
    T = len(costs)
    total = 0.0
    for t, c in enumerate(costs):
        # Broadcast c_t over every other turn's axis: shape (1, .., M_t, .., 1, K).
        total = total + c.reshape((1,) * t + (c.shape[0],) + (1,) * (T - t - 1) + (c.shape[1],))
    return np.asarray(total).reshape(-1, costs[0].shape[1])


def solve_full_horizon(
    pi: np.ndarray,
    costs: Sequence[np.ndarray],
    eps_total: float,
    d_m_total: float | None = None,
    dist: np.ndarray | None = None,
) -> FullHorizonResult:
    """Solve the Lemma's LP over r[s, z]; costs[t] is (M_t, K), d_m_total None leaves out x and the floor."""
    pi = np.asarray(pi, dtype=np.float64)
    costs = _as_costs(costs, pi.size)
    dist = discrete_distance_matrix(pi.size) if dist is None else dist
    # The Lemma's LP is the per-turn LP over O_1 x ... x O_T with cost sum_t c_t(o_t, s),
    # DP budget eps_T and floor d_m^(T) (d_m = 0 drops x and the floor rows, as in perturn.py).
    res = solve_perturn_lp(pi, sequence_costs(costs), dist, eps_total, 0.0 if d_m_total is None else d_m_total)
    shape = tuple(c.shape[0] for c in costs)
    return FullHorizonResult(res.status, res.table, res.objective, shape, res.solve_time_seconds, res.message)


def joint_bayes_error(pi: np.ndarray, table: np.ndarray) -> float:
    """Expected Bayes error of the final posterior: sum_z [sum_s pi r(z|s) - max_s pi r(z|s)]."""
    joint = np.asarray(pi)[:, None] * table
    return float(np.sum(joint.sum(axis=0) - joint.max(axis=0)))


def joint_distortion(pi: np.ndarray, table: np.ndarray, dist: np.ndarray) -> float:
    """Adversary's expected distortion over sequences: sum_z min_{s_hat} sum_s pi(s) r(z|s) d(s_hat, s)."""
    return float(np.sum(np.min(dist @ (np.asarray(pi)[:, None] * table), axis=0)))


def sequential_exact_cost(
    pi: np.ndarray,
    costs: Sequence[np.ndarray],
    eps_per_turn: Sequence[float],
    d_m_per_turn: Sequence[float] | None = None,
    dist: np.ndarray | None = None,
) -> SequentialExact:
    """Exact expected cost and final Bayes error of the sequential LP by enumerating the history tree."""
    pi = np.asarray(pi, dtype=np.float64)
    costs = _as_costs(costs, pi.size)
    T = len(costs)
    if len(eps_per_turn) != T or (d_m_per_turn is not None and len(d_m_per_turn) != T):
        raise ValueError(f"need one budget per turn (T={T})")
    d_m = [0.0] * T if d_m_per_turn is None else list(d_m_per_turn)
    dist = discrete_distance_matrix(pi.size) if dist is None else dist
    total = {"cost": 0.0, "bayes_error": 0.0, "n_lp": 0}

    def visit(t: int, post: np.ndarray, reach: float) -> None:
        if t == T:
            total["bayes_error"] += reach * (1.0 - float(post.max()))
            return
        res = solve_perturn_lp(post, costs[t], dist, eps_per_turn[t], d_m[t])
        total["n_lp"] += 1
        if not res.optimal:
            raise RuntimeError(f"per-turn LP at turn {t + 1} ended with status {res.status}: {res.message}")
        joint = post[:, None] * res.table  # joint[s, o] = pi_t(s) p_t(o | s)
        total["cost"] += reach * float(np.sum(joint * costs[t].T))
        for o, p_o in enumerate(joint.sum(axis=0)):
            if p_o > 0:
                visit(t + 1, bayes_update(post, res.table[:, o], floor=POSTERIOR_FLOOR), reach * float(p_o))

    visit(0, pi, 1.0)
    return SequentialExact(total["cost"], total["bayes_error"], total["n_lp"])
