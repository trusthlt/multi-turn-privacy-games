# Randomized-response channel and the Theorem 1 bound (used by make_fig8.py).
import numpy as np

D_M = 0.30      # per-turn Bayes-error floor d_m


def rr_channel(K, eps):
    """eps-DP randomized response.  Returns P with P[o, s] = P(o | s);
    each column (fixed s) sums to 1 and P(o|s)/P(o|s') <= e^eps."""
    a = np.exp(eps) / (np.exp(eps) + K - 1)   # stay prob
    b = 1.0 / (np.exp(eps) + K - 1)           # flip prob (a / b = e^eps)
    P = np.full((K, K), b)
    np.fill_diagonal(P, a)
    return P


def cpg_certificate(K, eps, d_m, T):
    """Capped posterior growth, odds form (Theorem 1).
    W_t <= min{ g_{Gamma_{1:t}}(W0), min_tau g_{Gamma_{tau+1:t}}(1-d_m) },
    with the odds-growth map g_G(v) = G v / (1 - v + G v)."""
    W0 = 1.0 / K
    gamma = np.exp(eps)                         # constant per turn

    def g(G, v):
        return G * v / (1.0 - v + G * v)

    Dcpg = np.zeros(T)
    for t in range(1, T + 1):
        dp_term = g(gamma ** t, W0)             # g_{Gamma_{1:t}}(W0)
        cap_term = min(g(gamma ** (t - tau), 1.0 - d_m)
                       for tau in range(1, t + 1))   # min at tau=t -> 1-d_m
        Dcpg[t - 1] = 1.0 - min(dp_term, cap_term)
    return Dcpg
