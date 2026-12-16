from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import polars as pl
from scipy.special import xlogy

from stochasticity_engine.core._types import MarkSupport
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
    *,
    smoothing: float = 0.,
) -> tuple[np.ndarray, float]:
    counts = np.bincount(
        dimensions * n_categories + codes,
        minlength=n_dimensions * n_categories,
    ).reshape(n_dimensions, n_categories)

    adjusted = counts + smoothing if smoothing else counts
    totals = adjusted.sum(axis=1, keepdims=True)

    # Without smoothing, unobserved dimensions have no fitted distribution.
    probabilities = np.divide(
        adjusted, totals,
        out=np.zeros_like(counts, dtype=float),
        where=totals > 0,
    )

    # Evaluate likelihood on observed counts, excluding smoothing pseudocounts.
    return probabilities, float(xlogy(counts, probabilities).sum())


def encode_mark_support(
    occurrences: pl.DataFrame,
    marks: Sequence[str],
    support: MarkSupport,
) -> pl.DataFrame:
    if unknown := set(support) - set(marks):
        raise ValueError(
            f"Support specified for unknown marks: {sorted(unknown)}.",
        )

    for name, values in support.items():
        if isinstance(values, str):
            raise ValueError(f"Provide a sequence of categories for {name!r}.")

        categories = tuple(str(value) for value in values)

        if (
            not categories
            or any(value is None for value in values)
            or len(set(categories)) != len(categories)
        ):
            raise ValueError(
                f"Support for {name!r} must contain distinct categories.",
            )

        column = occurrences[name].cast(pl.String)
        unseen = set(column.unique().to_list()) - set(categories)

        if unseen:
            raise ValueError(
                f"Observed {name!r} categories outside support: {sorted(unseen)}."
            )

        occurrences = occurrences.with_columns(
            column.cast(pl.Enum(categories))
        )

    return occurrences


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
