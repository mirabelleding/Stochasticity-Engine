from __future__ import annotations

from typing import NamedTuple

import numpy as np

from stochasticity_engine.mechanisms.marks import fit_categorical


class BatchFit(NamedTuple):
    sizes: np.ndarray
    probabilities: np.ndarray
    log_likelihood: float


def prepare_batches(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Group exact (timestamp, dimension) ties without changing occurrence order.
    order = np.lexsort((event_dimensions, timestamps))
    times, dims = timestamps[order], event_dimensions[order]
    boundaries = np.r_[
        0,
        np.flatnonzero(
            (times[1:] != times[:-1])
            | (dims[1:] != dims[:-1])
        ) + 1,
        order.size,
    ]
    first = order[boundaries[:-1]]
    sizes = np.diff(boundaries)
    mask = np.zeros(order.size, dtype=bool)
    mask[first] = True

    return mask, sizes[np.argsort(first)]


def fit_batch_sizes(
    sizes: np.ndarray,
    arrival_dimensions: np.ndarray,
    n_dimensions: int,
) -> BatchFit:
    support, codes = np.unique(sizes, return_inverse=True)
    probabilities, ll = fit_categorical(
        codes, arrival_dimensions, n_dimensions, support.size,
    )

    return BatchFit(support, probabilities, ll)
