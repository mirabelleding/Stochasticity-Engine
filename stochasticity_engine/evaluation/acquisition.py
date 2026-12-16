from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist


def categorical_kernel(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    # Each unequal mechanism specification halves the prior covariance.
    return np.exp2(
        -cdist(left, right, metric="hamming")
        * left.shape[1]
    )


def upper_confidence_bound(
    observed: np.ndarray,
    values: np.ndarray,
    candidates: np.ndarray,
    *,
    beta: float = 2.6,
) -> np.ndarray:
    """GP-UCB on a finite categorical space, with standardized utilities."""
    scale = values.std()
    standardized = (values - values.mean()) / (scale if scale > 0 else 1.)
    covariance = categorical_kernel(observed, observed)

    # Add diagonal jitter to stabilize Cholesky factorization.
    covariance.flat[::len(observed) + 1] += 1e-6
    factor = cho_factor(covariance, lower=True)
    cross = categorical_kernel(observed, candidates)
    mean = cross.T @ cho_solve(factor, standardized)

    # Clip small negative posterior variances caused by round-off.
    variance = np.maximum(
        1. - np.sum(cross * cho_solve(factor, cross), axis=0),
        0.,
    )

    return mean + beta * np.sqrt(variance)


def next_candidate(
    encoded: np.ndarray,
    remaining: list[int],
    observed: list[int],
    utilities: list[float],
    rng: np.random.Generator,
    *,
    initial_points: int,
) -> int:
    values = np.asarray(utilities, dtype=float)
    valid = np.isfinite(values)

    # Continue random exploration until initialization is complete
    # and enough finite objective observations are available.
    if len(observed) < initial_points or valid.sum() < 2:
        return int(rng.choice(remaining))

    acquisition = upper_confidence_bound(
        encoded[np.asarray(observed)[valid]],
        values[valid],
        encoded[remaining],
    )
    best = np.flatnonzero(acquisition == acquisition.max())

    return remaining[int(rng.choice(best))]
