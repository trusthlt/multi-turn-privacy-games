# Exact count bound of the mechanism-specific guarantee (used by make_fig8.py).
import numpy as np
from scipy.stats import binom


# A[m, n] = Pr[all K-1 competitors <= m | n trials spread uniformly over them]
def all_le_table(K, T):
    """Vectorized DP.  h(c,u)=sum_{j<=min(m,u)} Binom(j;u,1/c) h(c-1,u-j)."""
    Kc = K - 1
    U = np.arange(T + 1)
    idx = U[:, None] - U[None, :]                    # idx[u, j] = u - j
    pmf = {}
    for c in range(2, Kc + 1):
        JJ, UU = np.meshgrid(U, U)                   # UU[u,j]=u, JJ[u,j]=j
        pmf[c] = binom.pmf(JJ, UU, 1.0 / c)          # 0 where j > u
    A = np.zeros((T + 1, T + 1))
    for m in range(T + 1):
        h = np.zeros(T + 1); h[:min(m, T) + 1] = 1.0
        for c in range(2, Kc + 1):
            H = np.where(idx >= 0, h[np.clip(idx, 0, T)], 0.0)   # H[u,j]=h[u-j]
            Pm = pmf[c].copy(); Pm[:, m + 1:] = 0.0              # cap j <= m
            h = (Pm * H).sum(axis=1)
        A[m] = h
    return A


# Pr[some other label strictly out-counts the true one], floored at d_m
def counts_exact(K, eps, A, d_m, T):
    a = np.exp(eps) / (np.exp(eps) + K - 1)
    D = np.zeros(T)
    for t in range(1, T + 1):
        ks = np.arange(0, t + 1)
        pk = binom.pmf(ks, t, a)
        Acol = A[ks, t - ks]                           # Pr[all comp <= k | t-k]
        D[t - 1] = float(np.sum(pk * (1.0 - Acol)))
    return np.maximum(d_m, D)
