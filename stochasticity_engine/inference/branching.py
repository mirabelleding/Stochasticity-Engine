from __future__ import annotations

import numpy as np
from scipy.linalg import eig
from scipy.optimize import approx_fprime


BRANCHING_LIMIT = 1 - 1e-6


def spectral_radius(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def spectral_radius_gradient(matrix: np.ndarray) -> np.ndarray:
    values, left, right = eig(matrix, left=True, right=True)
    index = values.real.argmax()
    u, v = left[:, index].real, right[:, index].real
    overlap = u @ v
    # For a simple Perron root, d rho / d B_ij = u_i*v_j / (u^T*v).
    if (
        np.count_nonzero(np.isclose(values, values[index])) == 1
        and abs(overlap) > 1e-10
    ):
        return np.outer(u, v) / overlap

    # Repeated dominant eigenvalues need a local numerical approximation.
    return approx_fprime(
        matrix.ravel(),
        lambda p: spectral_radius(p.reshape(matrix.shape)),
    ).reshape(matrix.shape)


def mean_batch_sizes(
    event_dimensions: np.ndarray,
    arrival_counts: np.ndarray,
) -> np.ndarray:
    occurrences = np.bincount(
        event_dimensions, minlength=len(arrival_counts),
    )
    return np.divide(
        occurrences, arrival_counts,
        out=np.ones(len(arrival_counts)),
        where=arrival_counts > 0,
    )
