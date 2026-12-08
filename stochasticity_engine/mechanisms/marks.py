from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.special import xlogy

if TYPE_CHECKING:
    from stochasticity_engine.core.inputs import Inputs


class MarkFit(NamedTuple):
    categories: tuple[str, ...]
    probabilities: np.ndarray
    log_likelihood: float


def fit_categorical(
    codes: np.ndarray,
    dimensions: np.ndarray,
    n_dimensions: int,
    n_categories: int,
) -> tuple[np.ndarray, float]:
    counts = np.bincount(
        dimensions * n_categories + codes,
        minlength=n_dimensions * n_categories,
    ).reshape(n_dimensions, n_categories)
    totals = counts.sum(axis=1, keepdims=True)
    # No observed marks means no estimated distribution for that dimension.
    probabilities = np.divide(
        counts, totals,
        out=np.zeros_like(counts, dtype=float),
        where=totals > 0,
    )

    return probabilities, float(xlogy(counts, probabilities).sum())


def fit_marks(
    inputs: Inputs,
    event_dimensions: np.ndarray,
    n_dimensions: int,
) -> dict[str, MarkFit]:
    fitted = {}
    for name in inputs.columns_mapping.marks:
        column = inputs.occurrences[name]
        categories = tuple(column.dtype.categories.to_list())
        probabilities, ll = fit_categorical(
            column.to_physical()
            .to_numpy()
            .astype(np.int64, copy=False),
            event_dimensions, n_dimensions, len(categories),
        )
        fitted[name] = MarkFit(categories, probabilities, ll)

    return fitted
