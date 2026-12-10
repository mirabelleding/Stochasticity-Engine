from __future__ import annotations

from math import ceil, isfinite, sqrt

import numpy as np

from stochasticity_engine.specifications import (
    LogarithmicTrend,
    PolynomialTrend,
    SaturatingTrend,
)

NonlinearTrend = PolynomialTrend | LogarithmicTrend | SaturatingTrend
_MAX_TREND_SEGMENTS = 100_000


def elapsed_hours(timestamps: np.ndarray, origin: np.datetime64) -> np.ndarray:
    # Subtract before converting to floating-point hours.
    return (timestamps - origin) / np.timedelta64(1, "h")


def linear_log_trend(hours: np.ndarray, slope: float) -> np.ndarray:
    # log g(t) = beta * t, with t measured from the observation origin.
    return slope * hours


def nonlinear_labels(trend: NonlinearTrend) -> tuple[str, ...]:
    if isinstance(trend, PolynomialTrend):
        return tuple(f"normalized time^{p}" for p in range(1, trend.degree + 1))

    if isinstance(trend, LogarithmicTrend):
        return ("logarithmic amplitude",)

    return ("saturation amplitude",)


def nonlinear_values(trend: NonlinearTrend, time: np.ndarray) -> np.ndarray:
    if isinstance(trend, PolynomialTrend):
        return time[:, None] ** np.arange(1, trend.degree + 1)

    if isinstance(trend, LogarithmicTrend):
        with np.errstate(divide="ignore"):
            values = np.logaddexp(0., np.log(trend.rate) + np.log(time))

    else:
        with np.errstate(over="ignore"):
            values = -np.expm1(-trend.rate * time)

    return values[:, None]


def _curvature_root(
    trend: NonlinearTrend,
    left: float | np.ndarray,
    right: float | np.ndarray,
) -> float | np.ndarray:
    # Square root of an upper bound on |f''| for every basis column.
    if isinstance(trend, PolynomialTrend):
        return np.maximum.reduce([
            sqrt(p * (p - 1)) * np.power(right, (p - 2) / 2)
            for p in range(2, trend.degree + 1)
        ])

    if isinstance(trend, LogarithmicTrend):
        return np.where(
            np.asarray(left) == 0.,
            trend.rate,
            1 / (1 / trend.rate + left),
        )

    return trend.rate * np.exp(-trend.rate * left / 2)


def nonlinear_grid(
    trend: NonlinearTrend,
    origin: np.datetime64,
    scale: float,
    start: np.datetime64,
    end: np.datetime64,
) -> np.ndarray:
    """Deterministic interpolation mesh anchored to the training time scale.

    Each basis column has interpolation error bounded by tolerance, up to
    floating-point precision. The log-intensity error is consequently bounded
    by tolerance times the L1 norm of its nonlinear trend coefficients.
    """
    lo, hi = elapsed_hours(np.array([start, end]), origin) / scale

    if not 0 <= lo <= hi or not np.isfinite(hi):
        raise ValueError(
            "Nonlinear trends require finite time after the training origin."
        )

    # Use microsecond mesh offsets for ordinary spans, nanoseconds for short spans.
    # Original event timestamps are never rounded to the mesh.
    unit = "ns" if scale < 1 / 3600 else "us"
    ticks = scale / (np.timedelta64(1, unit) / np.timedelta64(1, "h"))
    padding = 1 / ticks
    left, right = 0., 1.
    pieces = []
    count = 0

    # Dyadic blocks make the mesh independent of the requested time range.
    # The extra factor of two in the density allows for timestamp rounding.
    # For linear interpolation the error is at most max(|f''|) * step**2 / 8.
    while True:
        if right >= lo - padding:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                density = (
                    (right - left) * _curvature_root(trend, left, right)
                    / sqrt(2 * trend.tolerance)
                )

            if not isfinite(density) or density > _MAX_TREND_SEGMENTS - count:
                raise ValueError(
                    "Nonlinear trend mesh exceeds its segment budget; reduce the "
                    "forecast horizon, trend degree or rate, or increase tolerance."
                )

            n = max(1, ceil(density))
            count += n

            if count > _MAX_TREND_SEGMENTS:
                raise ValueError("Nonlinear trend mesh exceeds its segment budget.")

            pieces.append(left + (right - left) * np.arange(n) / n)

        if right > hi + padding:
            pieces.append(np.array([right]))
            break

        left, right = right, 2 * right

    with np.errstate(over="ignore", invalid="ignore"):
        offsets = np.rint(np.concatenate(pieces) * ticks)

    if not np.isfinite(offsets).all() or offsets[-1] >= 2**63:
        raise ValueError("Nonlinear trend mesh exceeds timestamp range.")

    grid = origin + offsets.astype(f"timedelta64[{unit}]")

    if (
        grid[0] > start
        or grid[-1] <= end
        or np.any(grid[1:] <= grid[:-1])
    ):
        raise ValueError(
            "Nonlinear trend mesh exceeds timestamp precision or range."
        )

    # Verify the curvature bound after conversion to representable timestamps.
    normalized = elapsed_hours(grid, origin) / scale

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        error = (
            _curvature_root(trend, normalized[:-1], normalized[1:])
            * np.diff(normalized)
        )

    if not np.isfinite(error).all() or np.any(error > sqrt(8 * trend.tolerance)):
        raise ValueError("Timestamp precision is insufficient for trend tolerance.")

    return grid


def nonlinear_basis(
    trend: NonlinearTrend,
    origin: np.datetime64,
    scale: float,
    timestamps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if not len(timestamps):
        shape = 0, len(nonlinear_labels(trend))
        return np.empty(shape), np.empty(shape)

    grid = nonlinear_grid(
        trend,
        origin,
        scale,
        timestamps.min(),
        timestamps.max(),
    )
    knot_values = nonlinear_values(trend, elapsed_hours(grid, origin) / scale)
    widths = elapsed_hours(grid[1:], grid[:-1])
    slopes = np.diff(knot_values, axis=0) / widths[:, None]
    indices = np.searchsorted(grid, timestamps, side="right") - 1
    derivatives = slopes[indices]
    offsets = elapsed_hours(timestamps, grid[indices])

    return knot_values[indices] + offsets[:, None] * derivatives, derivatives
