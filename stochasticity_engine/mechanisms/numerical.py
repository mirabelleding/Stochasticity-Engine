from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _log_exprel(x: float) -> float:
    a = abs(x)

    if a == 0.:
        return 0.

    return max(x, 0.) + np.log(-np.expm1(-a) / a)


@njit(cache=True, inline="always")
def _mean_fraction(x: float) -> float:
    a = abs(x)

    if a < .01:
        return .5 + x / 12 - x**3 / 720 + x**5 / 30240

    lower = 1 / a - np.exp(-a) / (-np.expm1(-a))

    return 1 - lower if x > 0. else lower


@njit(cache=True, inline="always")
def _row_dot(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    row: int,
    params: np.ndarray,
) -> float:
    total = 0.

    for j in range(indptr[row], indptr[row + 1]):
        total += data[j] * params[indices[j]]

    return total


@njit(cache=True)
def integrate_design(
    params: np.ndarray,
    hours: np.ndarray,
    log_hours: np.ndarray,
    dimensions: np.ndarray,
    totals: np.ndarray,
    log_rates: np.ndarray | None,
    value_data: np.ndarray,
    value_indices: np.ndarray,
    value_indptr: np.ndarray,
    slope_data: np.ndarray,
    slope_indices: np.ndarray,
    slope_indptr: np.ndarray,
    gradient: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Fused sparse integration and pullback; normalize within each dimension.
    n = len(hours)
    peak = np.full(len(totals), -np.inf)
    weights = np.empty(n)
    change = np.empty(n)

    for i in range(n):
        value = _row_dot(value_data, value_indices, value_indptr, i, params)
        slope = _row_dot(slope_data, slope_indices, slope_indptr, i, params)
        change[i] = slope * hours[i]
        weight = log_hours[i] + value + _log_exprel(change[i])
        weights[i] = weight
        d = dimensions[i]
        peak[d] = max(peak[d], weight)

    sums = np.zeros(len(totals))

    for i in range(n):
        d = dimensions[i]
        weights[i] = np.exp(weights[i] - peak[d])
        sums[d] += weights[i]

    log_totals = peak + np.log(sums)
    counts = (
        totals.astype(np.float64)
        if log_rates is None
        else np.exp(log_rates + log_totals)
    )

    if not gradient:
        return log_totals, np.empty(0), counts

    gradient = np.zeros(len(params))

    for i in range(n):
        d = dimensions[i]
        expected = weights[i] * counts[d] / sums[d]
        moment = expected * hours[i] * _mean_fraction(change[i])

        for j in range(value_indptr[i], value_indptr[i + 1]):
            gradient[value_indices[j]] += value_data[j] * expected

        for j in range(slope_indptr[i], slope_indptr[i + 1]):
            gradient[slope_indices[j]] += slope_data[j] * moment

    return log_totals, gradient, counts


@njit(cache=True)
def exposure_rates(
    rates: np.ndarray,
    offsets: np.ndarray,
    dimensions: np.ndarray,
    updates: np.ndarray,
) -> np.ndarray:
    # Sum active rates afresh; incremental subtraction can lose small rates.
    active = np.zeros(len(rates), dtype=np.int64)
    totals = np.empty(len(offsets) - 2)

    for i in range(len(totals)):
        for j in range(offsets[i], offsets[i + 1]):
            active[dimensions[j]] += updates[j]

        total = 0.

        for j in range(len(rates)):
            total += rates[j] * active[j]

        totals[i] = total

    return totals
