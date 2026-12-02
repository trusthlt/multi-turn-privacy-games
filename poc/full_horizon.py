#!/usr/bin/env python
# Cost of local optimality on the toy bundle: full-horizon LP (exact optimum) versus the sequential LP.
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from poc import toy_inputs
from privseq.lp.full_horizon import (
    joint_bayes_error, joint_distortion, sequential_exact_cost, solve_full_horizon,
)
from privseq.lp.perturn import solve_perturn_lp
from privseq.lp.posterior import discrete_distance_matrix

HERE = Path(__file__).resolve().parent
EPS_TOTALS = (0.5, 1.0, 2.5)
HORIZONS = (2, 3)
M_PRIMES = (2, 3)
FLOOR_FRACTION = 0.5  # floor instance: d_m_total = this fraction of the prior ceiling 1 - max prior
TOL = 1e-7


def draw_instance(rows: list[dict], cost: np.ndarray, T: int, m: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Per turn: m distinct topics, then one public rewrite of each, so every candidate is cheap for one secret."""
    topics = sorted({r["topic"] for r in rows if r["kind"] == "rewrite"})
    turns = []
    for _ in range(T):
        picked = rng.choice(topics, size=m, replace=False)
        ids = [int(rng.choice([i for i, r in enumerate(rows) if r["kind"] == "rewrite" and r["topic"] == top]))
               for top in picked]
        turns.append(cost[ids])
    return turns


def table_ok(pi: np.ndarray, table: np.ndarray, eps: float) -> bool:
    """Rows sum to 1, entries >= 0 and r(z|s) <= e^eps r(z|s') for every s, s', z, all within TOL."""
    rows_ok = np.allclose(table.sum(axis=1), 1.0, atol=TOL) and table.min() >= -TOL
    dp_gap = table[:, None, :] - math.exp(eps) * table[None, :, :]  # [s, s', z]
    return bool(rows_ok and dp_gap.max() <= TOL)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-horizon LP versus sequential LP on the toy bundle.")
    parser.add_argument("--bundle", type=Path, default=HERE / "toy_bundle.json", help="toy bundle (default: poc/toy_bundle.json)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the candidate draw (default: 0)")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    data = toy_inputs({"_dir": bundle.parent, "bundle": bundle.name, "M": max(M_PRIMES)})
    rows = json.loads(bundle.read_text(encoding="utf-8"))["pool"]
    cost = data["cost_builder"](range(len(rows)), 0, 0)  # (P, K), the cost rule of mode A
    K = len(data["categories"])
    pi = np.full(K, 1.0 / K)
    dist = discrete_distance_matrix(K)
    instances = {(T, m): draw_instance(rows, cost, T, m, np.random.default_rng([args.seed, T, m]))
                 for T in HORIZONS for m in M_PRIMES}
    failures: list[str] = []

    print(f"Full-horizon LP vs sequential LP (eps_T / T per turn), toy bundle, K={K}, uniform prior, "
          f"no distortion floor, seed {args.seed}")
    print(f"{'eps_T':>5} {'T':>2} {'M':>2} {'M^T':>4} {'C_seq':>8} {'C_full':>8} {'rel gap':>8} "
          f"{'BayesErr seq':>12} {'BayesErr full':>13}")
    gaps: dict[float, list[float]] = {e: [] for e in EPS_TOTALS}
    no_floor_cost = {}
    for eps in EPS_TOTALS:
        for (T, m), costs in instances.items():
            seq = sequential_exact_cost(pi, costs, [eps / T] * T, dist=dist)
            full = solve_full_horizon(pi, costs, eps, dist=dist)
            if not full.optimal:
                failures.append(f"full-horizon LP {full.status} at eps_T={eps}, T={T}, M={m}")
                continue
            no_floor_cost[eps, T, m] = full.objective
            if full.objective > seq.cost + TOL:
                failures.append(f"C_full > C_seq at eps_T={eps}, T={T}, M={m}")
            if not table_ok(pi, full.table, eps):
                failures.append(f"joint table breaks DP or row sums at eps_T={eps}, T={T}, M={m}")
            gap = (seq.cost - full.objective) / full.objective if full.objective > TOL else None
            if gap is not None:
                gaps[eps].append(gap)
            print(f"{eps:5.1f} {T:2d} {m:2d} {m ** T:4d} {seq.cost:8.4f} {full.objective:8.4f} "
                  f"{'n/a' if gap is None else f'{100 * gap:7.2f}%':>8} {seq.bayes_error:12.4f} "
                  f"{joint_bayes_error(pi, full.table):13.4f}")
    print("mean relative gap per eps_T: " + ", ".join(
        f"{e}: {'n/a' if not g else f'{100 * np.mean(g):.2f}%'}" for e, g in gaps.items()))

    # Floor instance: sequence-level floor on the largest instance at the loosest budget.
    T, m, eps = max(HORIZONS), max(M_PRIMES), max(EPS_TOTALS)
    d_m_total = FLOOR_FRACTION * (1.0 - pi.max())
    floored = solve_full_horizon(pi, instances[T, m], eps, d_m_total=d_m_total, dist=dist)
    if not floored.optimal:
        failures.append(f"floor instance {floored.status}")
    else:
        reached = joint_distortion(pi, floored.table, dist)
        print(f"floor instance (eps_T={eps}, T={T}, M={m}, d_m_total={d_m_total:.2f}): cost {floored.objective:.4f} "
              f"(no floor {no_floor_cost[eps, T, m]:.4f}), adversary distortion {reached:.4f}")
        if reached < d_m_total - TOL or floored.objective < no_floor_cost[eps, T, m] - TOL:
            failures.append("floor instance misses the floor or costs less than the no-floor optimum")
        if not table_ok(pi, floored.table, eps):
            failures.append("floor instance table breaks DP or row sums")

    # At T = 1 the full-horizon LP is the per-turn LP at the prior.
    one_turn = instances[min(HORIZONS), max(M_PRIMES)][:1]
    for eps in EPS_TOTALS:
        full, single = solve_full_horizon(pi, one_turn, eps, dist=dist), solve_perturn_lp(pi, one_turn[0], dist, eps, 0.0)
        if not (full.optimal and single.optimal) or abs(full.objective - single.objective) > TOL:
            failures.append(f"T=1 full-horizon cost differs from the per-turn LP at eps_T={eps}")

    print("checks (C_full <= C_seq, DP and row sums, floor met, T=1 equals per-turn): "
          + ("all passed" if not failures else "FAILED: " + "; ".join(failures)))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
