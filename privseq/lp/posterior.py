# Posterior and distortion helpers.
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Posteriors are clipped below at this value and renormalized.
POSTERIOR_FLOOR = 1e-12


def _as_distribution(pi: np.ndarray, name: str = "pi") -> np.ndarray:
    """Return `pi` as a float64 1-D array after checking it is a distribution."""
    arr = np.asarray(pi, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"{name} must be a non-empty 1-D array, got shape {arr.shape}")
    if np.any(~np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{name} must be finite and non-negative, got {arr}")
    total = arr.sum()
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"{name} must sum to 1, got sum={total}")
    return arr


def clip_and_renormalize(pi: np.ndarray, floor: float = POSTERIOR_FLOOR) -> np.ndarray:
    """Clip entries below `floor` up to `floor`, then renormalize to sum 1."""
    arr = np.maximum(np.asarray(pi, dtype=np.float64), floor)
    return arr / arr.sum()


def bayes_update(pi: np.ndarray, likelihood: np.ndarray, floor: float = POSTERIOR_FLOOR) -> np.ndarray:
    """One Bayes step: pi'(s) is proportional to pi(s) * likelihood(s).

    Args:
        pi: current posterior (K,).
        likelihood: p_t(o_t | s) for every s, i.e. the column of the released
            candidate in the selection table (K,).
        floor: posterior floor; entries below it are clipped up to it and the
            result is renormalized.

    Raises:
        ValueError: if the released candidate has zero probability under every
            secret with positive posterior mass (the update is undefined).
    """
    prior = _as_distribution(pi)
    lik = np.asarray(likelihood, dtype=np.float64)
    if lik.shape != prior.shape:
        raise ValueError(f"likelihood shape {lik.shape} does not match pi shape {prior.shape}")
    if np.any(lik < 0) or np.any(~np.isfinite(lik)):
        raise ValueError(f"likelihood must be finite and non-negative, got {lik}")
    joint = prior * lik
    total = joint.sum()
    if total <= 0:
        raise ValueError("Released candidate has zero probability under the current posterior")
    return clip_and_renormalize(joint / total, floor)


def discrete_distance_matrix(K: int) -> np.ndarray:
    """0/1 distortion d(s_hat, s) = 1[s_hat != s] as a (K, K) matrix."""
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    return 1.0 - np.eye(K)


def semantic_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Semantic distortion from category-name embeddings.

    d(a, b) = 1 - cos(e_a, e_b), with a zero diagonal, divided by its maximum
    off-diagonal value so that d_max = 1.

    Args:
        embeddings: (K, d) array, one row per category (need not be normalized).

    Raises:
        ValueError: on a zero-norm embedding or if all categories coincide
            (maximum distance 0, so no normalization is possible).
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] < 2:
        raise ValueError(f"embeddings must be (K, d) with K >= 2, got shape {emb.shape}")
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("embeddings contain a zero vector")
    unit = emb / norms
    dist = 1.0 - unit @ unit.T
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, None)  # cosine rounding can give -1e-16
    dist = (dist + dist.T) / 2.0  # exact symmetry
    d_max = dist.max()
    if d_max <= 0:
        raise ValueError("All category embeddings are identical; semantic distance is undefined")
    return dist / d_max
