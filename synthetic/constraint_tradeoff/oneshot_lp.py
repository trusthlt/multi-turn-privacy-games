# Single-turn privacy LP (DP rows, distance floor, or both), solved with HiGHS.
import numpy as np
from scipy.optimize import linprog


def mech_uniform_random(M, K):
    return np.full((M, K), 1.0 / M)


def solve_one_shot_lp(pi, cost, epsilon=None, d_m=None,
                      d_eps=None, d_dist=None):
    """Per-turn LP. mode determined by which of (epsilon, d_m) are not None:
       both -> joint; only epsilon -> dp_only; only d_m -> dist_only.
       Returns p (M, K) or None on infeasibility."""
    M, K = cost.shape
    has_eps = epsilon is not None
    has_dm = d_m is not None
    if not (has_eps or has_dm):
        return mech_uniform_random(M, K)  # no constraints -> any (use uniform)

    if d_eps is None:
        d_eps = 1.0 - np.eye(K)
    if d_dist is None:
        d_dist = 1.0 - np.eye(K)

    n_p = M * K
    n_aux = M if has_dm else 0
    n_vars = n_p + n_aux

    c_obj = np.zeros(n_vars)
    for o in range(M):
        for s in range(K):
            c_obj[o * K + s] = pi[s] * cost[o, s]

    A_ub_rows, b_ub_vals = [], []
    if has_dm:
        # x[o] <= sum_s pi[s] p(o|s) d_dist(s_hat, s) for each (o, s_hat)
        for o in range(M):
            for s_hat in range(K):
                row = np.zeros(n_vars)
                for s in range(K):
                    row[o * K + s] = -pi[s] * d_dist[s_hat, s]
                row[n_p + o] = 1.0
                A_ub_rows.append(row); b_ub_vals.append(0.0)
        # sum_o x[o] >= d_m
        row = np.zeros(n_vars)
        for o in range(M):
            row[n_p + o] = -1.0
        A_ub_rows.append(row); b_ub_vals.append(-d_m + 1e-9)
    if has_eps:
        for o in range(M):
            for s in range(K):
                for sp in range(K):
                    if s == sp:
                        continue
                    row = np.zeros(n_vars)
                    row[o * K + s] = 1.0
                    row[o * K + sp] = -np.exp(epsilon * d_eps[s, sp])
                    A_ub_rows.append(row); b_ub_vals.append(0.0)

    A_ub = np.array(A_ub_rows); b_ub = np.array(b_ub_vals)
    A_eq_rows = []
    for s in range(K):
        row = np.zeros(n_vars)
        for o in range(M):
            row[o * K + s] = 1.0
        A_eq_rows.append(row)
    A_eq = np.array(A_eq_rows); b_eq = np.ones(K)

    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0.0, None)] * n_vars, method="highs")
    if not res.success:
        return None
    return res.x[:n_p].reshape(M, K)
