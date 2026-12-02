# Composition certificate (paper Section 5).
from __future__ import annotations

import math
from typing import NamedTuple, Sequence

TERM_DP = "dp"
TERM_FLOOR = "floor"


class CPGResult(NamedTuple):
    """Value of b_cpg and the term that attained the minimum.

    term: 'dp' for g_{Gamma_{1:T}}(W0), 'floor' for a floor term.
    tau: the 1-indexed turn of the attaining floor term (None for 'dp').
    Ties are broken in the order dp, tau = 1, 2, ..., T.
    """

    value: float
    term: str
    tau: int | None

    @property
    def label(self) -> str:
        """Short text form: 'dp' or 'floor@tau'."""
        return TERM_DP if self.term == TERM_DP else f"{TERM_FLOOR}@{self.tau}"


def _eps_value(eps: float | None) -> float:
    if eps is None:
        return math.inf
    eps = float(eps)
    if math.isnan(eps) or eps < 0:
        raise ValueError(f"eps must be >= 0, None or inf, got {eps}")
    return eps


def odds_map(Gamma: float, v: float) -> float:
    """g_Gamma(v) = Gamma v / (1 - v + Gamma v) for Gamma >= 1 (or inf) and v in [0, 1]."""
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"v must be in [0, 1], got {v}")
    if Gamma < 0 or math.isnan(Gamma):
        raise ValueError(f"Gamma must be >= 0, got {Gamma}")
    if math.isinf(Gamma):
        return 1.0 if v > 0 else 0.0
    denom = 1.0 - v + Gamma * v
    return 0.0 if denom == 0 else Gamma * v / denom


def error_floor_from_semantic(d_m_sem: float, d_max: float = 1.0) -> float:
    """Lemma 2: a semantic floor d_m_sem implies a 0/1-error floor d_m_sem / d_max."""
    if d_max <= 0:
        raise ValueError(f"d_max must be > 0, got {d_max}")
    return d_m_sem / d_max


def _gamma_suffix(eps: Sequence[float], start: int) -> float:
    """Gamma_{start+1:T} for a 0-indexed eps list, i.e. exp(sum(eps[start:]))."""
    total = math.fsum(eps[start:])
    return math.inf if math.isinf(total) else math.exp(total)


def b_cpg(eps: Sequence[float | None], floors: Sequence[float], W0: float) -> CPGResult:
    """Composition bound on the adversary's success probability.

    Args:
        eps: per-turn budgets eps_1..eps_T (None or inf for "no DP").
        floors: per-turn 0/1-error floors f_1..f_T in [0, 1].
        W0: max prior probability, max_s pi_1(s).

    Returns:
        CPGResult(value, term, tau).
    """
    eps_vals = [_eps_value(e) for e in eps]
    if len(floors) != len(eps_vals):
        raise ValueError(f"eps and floors must have the same length, got {len(eps_vals)} and {len(floors)}")
    if not 0.0 <= W0 <= 1.0:
        raise ValueError(f"W0 must be in [0, 1], got {W0}")
    best = CPGResult(odds_map(_gamma_suffix(eps_vals, 0), W0), TERM_DP, None)
    for idx, floor in enumerate(floors):
        if not 0.0 <= floor <= 1.0:
            raise ValueError(f"floors must be in [0, 1], got {floor} at turn {idx + 1}")
        value = odds_map(_gamma_suffix(eps_vals, idx + 1), 1.0 - floor)
        if value < best.value:
            best = CPGResult(value, TERM_FLOOR, idx + 1)
    return best


def bound_DT(eps: Sequence[float | None], floors: Sequence[float], W0: float) -> float:
    """Guaranteed final Bayes error: 1 - b_cpg(eps, floors, W0)."""
    return 1.0 - b_cpg(eps, floors, W0).value


def session_floor(eps_tau: float | None, floor_tau: float) -> float:
    """Lemma 3 (per-session floor), for one session with last answered turn tau.

    The turn-tau LP was feasible with 0/1 floor floor_tau, so 1 - max_s pi_tau(s) >= floor_tau,
    and one eps_tau-DP release multiplies the realized posterior odds by at most e^{eps_tau}:

        1 - max_s pi_{tau+1}(s | o_{1:tau}) >= 1 - g_{e^{eps_tau}}(1 - floor_tau)

    for every realization, stopped or not. eps None or inf (no DP) gives 0.
    """
    if not 0.0 <= floor_tau <= 1.0:
        raise ValueError(f"floor_tau must be in [0, 1], got {floor_tau}")
    eps = _eps_value(eps_tau)
    gamma = math.inf if math.isinf(eps) else math.exp(eps)
    return 1.0 - odds_map(gamma, 1.0 - floor_tau)


def stopped_bound(eps: Sequence[float | None], floors: Sequence[float], W0: float, tau: int) -> float:
    """Bound for a session stopped after turn tau (turns 1..tau answered).

    Theorem 1 evaluated on the prefix 1..tau:

        1 - min( g_{Gamma_{1:tau}}(W0), min_{j <= tau} g_{Gamma_{j+1:tau}}(1 - floors[j]) )

    tau = 0 (nothing released) gives 1 - W0.
    """
    if not 0 <= tau <= len(eps):
        raise ValueError(f"tau must be in [0, {len(eps)}], got {tau}")
    if len(floors) != len(eps):
        raise ValueError(f"eps and floors must have the same length, got {len(eps)} and {len(floors)}")
    return bound_DT(list(eps)[:tau], list(floors)[:tau], W0)
