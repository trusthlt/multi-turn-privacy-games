# Simulation of the capped randomized-response mechanism (used by make_fig8.py).
import numpy as np

from cpg_validation import rr_channel


# largest posterior on any secret after one release, for mixing weight lam
def _worst_post_vec(pi, R, lam, K):
    C = lam[:, None, None] * R[None] + (1 - lam[:, None, None]) * (1.0 / K)
    joint = pi[:, None, :] * C
    Po = joint.sum(2)
    return (joint / np.maximum(Po[:, :, None], 1e-15)).max(2).max(1)


# largest lam in [0, 1] that keeps every possible release at or above the floor d_m
def _capped_lambda_vec(pi, R, K, d_m):
    N = pi.shape[0]; target = 1.0 - d_m; lam = np.ones(N)
    need = _worst_post_vec(pi, R, np.ones(N), K) > target
    if need.any():
        pin = pi[need]; lo = np.zeros(pin.shape[0]); hi = np.ones(pin.shape[0])
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            ok = _worst_post_vec(pin, R, mid, K) <= target
            lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
        lam[need] = lo
    return lam


# N trajectories: draw a release, update the posterior exactly, average the Bayes error
def op_rollout(K, eps, d_m, T, N, rng):
    R = rr_channel(K, eps)
    pi = np.full((N, K), 1.0 / K); s = rng.integers(0, K, N); risk = np.zeros((N, T))
    for t in range(T):
        lam = _capped_lambda_vec(pi, R, K, d_m)
        col = lam[:, None] * R[:, s].T + (1 - lam[:, None]) / K
        col /= col.sum(1, keepdims=True)
        o = (col.cumsum(1) > rng.random((N, 1))).argmax(1)
        Co = lam[:, None] * R[o, :] + (1 - lam[:, None]) / K
        pi = pi * Co; pi /= pi.sum(1, keepdims=True)
        risk[:, t] = 1.0 - pi.max(1)
    return risk.mean(0)
