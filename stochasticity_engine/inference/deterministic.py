from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.special import exprel, xlogy

from stochasticity_engine.core.errors import ConvergenceError
from stochasticity_engine.core.parameters import parameter_slices
from stochasticity_engine.mechanisms.baseline import fit_baseline
from stochasticity_engine.mechanisms.baseline_design import (
    BaselineDesign,
    prepare_design_integral,
)
from stochasticity_engine.mechanisms.changepoints import (
    changepoint_index,
    split_exposure,
)
from stochasticity_engine.mechanisms.periodicity import (
    WEEK_HOURS,
    calendar_exposure,
    weekly_hour_index,
)
from stochasticity_engine.mechanisms.trend import elapsed_hours


class DeterministicFit(NamedTuple):
    rates: np.ndarray
    params: np.ndarray
    log_likelihood: float
    origin: np.datetime64
    trend_scale_hours: float
    optimization: OptimizeResult | None


def _weekly_segments(
    starts: np.ndarray, ends: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hour = np.timedelta64(1, "h")
    a = starts.astype("datetime64[h]")
    b = ends.astype("datetime64[h]")
    spans = (b - a).astype(np.int64)
    counts = np.maximum(spans - 1, 0)
    unique_hours = np.minimum(counts, WEEK_HOURS)
    rows = np.repeat(np.arange(len(starts)), unique_hours)
    offsets = np.arange(rows.size) - np.repeat(
        np.cumsum(unique_hours) - unique_hours, unique_hours
    )
    # One representative per weekly hour, with its number of repetitions.
    middle = a[rows] + (offsets + 1).astype("timedelta64[h]")
    repeats = 1 + (counts[rows] - 1 - offsets) // WEEK_HOURS
    tail = (spans > 0) & (ends > b)

    return (
        np.concatenate((starts, middle, b[tail])),
        np.concatenate((
            (np.minimum(ends, a + hour) - starts) / hour,
            np.ones(rows.size),
            (ends[tail] - b[tail]) / hour,
        )),
        np.concatenate((
            np.ones(len(starts), dtype=np.int64),
            repeats,
            np.ones(np.count_nonzero(tail), dtype=np.int64),
        )),
        np.concatenate((np.arange(len(starts)), rows, np.flatnonzero(tail))),
    )


def _log_exprel(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.) + np.log(exprel(-np.abs(x)))


def _mean_fraction(x: np.ndarray) -> np.ndarray:
    # d log(exprel(x)) / dx; series avoids cancellation near zero.
    x = np.asarray(x, dtype=float)
    a = np.abs(x)
    small = a < 0.01
    result = np.empty_like(x)
    z = x[small]
    result[small] = (
        0.5 + z / 12
        - z**3 / 720
        + z**5 / 30240
    )
    z = a[~small]
    lower = 1 / z - np.exp(-z) / (-np.expm1(-z))
    result[~small] = np.where(x[~small] > 0, 1 - lower, lower)

    return result


def _trend_weights(
    slope: float,
    starts: np.ndarray,
    durations: np.ndarray,
    repeat_rows: np.ndarray,
    repeats: np.ndarray,
    log_repeats: np.ndarray,
    period: float,
    log_hours: np.ndarray,
    *, gradient: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    change = slope * durations
    log_weights = log_hours + slope * starts + _log_exprel(change)
    mean = starts + durations * _mean_fraction(change) if gradient else np.empty(0)

    if repeat_rows.size:
        z = np.array(slope * period)
        nz = repeats * z
        # Sum exp(j*z), j=0,...,n-1, using a stable geometric series.
        log_weights[repeat_rows] += (
            log_repeats + _log_exprel(nz) - _log_exprel(z)
        )
        if gradient:
            mean[repeat_rows] += period * (
                repeats * _mean_fraction(nz) - _mean_fraction(z)
            )
    return log_weights, mean


def prepare_baseline_integral(
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    totals: np.ndarray,
    *,
    calendar: bool = False,
    trend: bool = False,
    changepoints: np.ndarray | None = None,
    design: BaselineDesign | None = None,
) -> tuple[
    Callable[[np.ndarray, np.ndarray | None], tuple[np.ndarray, np.ndarray, np.ndarray]],
    np.datetime64, float,
]:
    if design is not None:
        return prepare_design_integral(design, starts, ends, interval_dimensions, totals)

    n_cuts = 0 if changepoints is None else len(changepoints)
    cal, tr, cp = parameter_slices(calendar, trend, n_cuts)
    n_dimensions = totals.size
    origin = starts.min()
    scale = (
        float((ends.max() - origin) / np.timedelta64(1, "h"))
        if trend
        else 1.
    )

    if n_cuts:
        starts, ends, interval_dimensions, regimes = split_exposure(
            starts, ends, interval_dimensions, changepoints
        )
    else:
        regimes = np.zeros(len(starts), dtype=np.int64)

    if not cp.stop:
        log_exposure = np.log(
            np.bincount(
                interval_dimensions,
                weights=(ends - starts) / np.timedelta64(1, "h"),
                minlength=n_dimensions,
            )
        )

        def integrate(
            params: np.ndarray, log_rates: np.ndarray | None = None,
            *, gradient: bool = True,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            counts = (
                totals
                if log_rates is None
                else np.exp(log_rates + log_exposure)
            )
            return log_exposure, np.empty(0), counts

        return integrate, origin, scale

    repeats = None
    if trend:
        if calendar:
            starts, hours, repeats, rows = _weekly_segments(starts, ends)
            interval_dimensions, regimes = interval_dimensions[rows], regimes[rows]
        else:
            hours = (ends - starts) / np.timedelta64(1, "h")
        times = elapsed_hours(starts, origin) / scale
        durations = hours / scale
        if calendar:
            bins = weekly_hour_index(starts)
    else:
        # Aggregate by observed dimension/regime; avoid empty regime tensors.
        if n_cuts:
            groups, inverse = np.unique(
                interval_dimensions * (n_cuts + 1) + regimes, return_inverse=True
            )

        else:
            groups, inverse = np.arange(n_dimensions), interval_dimensions

        if calendar:
            exposure = calendar_exposure(
                starts, ends, inverse, len(groups),
            ).reshape(-1, WEEK_HOURS)
            rows, bins = np.nonzero(exposure)
            hours = exposure[rows, bins]
            groups = groups[rows]

        else:
            hours = np.bincount(
                inverse,
                weights=(ends - starts) / np.timedelta64(1, "h"),
            )
        interval_dimensions, regimes = np.divmod(groups, n_cuts + 1)

    log_hours = np.log(hours)

    if calendar:
        weekdays, hour_indices = np.divmod(bins, 24)

    if repeats is not None:
        repeat_rows = np.flatnonzero(repeats > 1)
        repeats = repeats[repeat_rows]
        log_repeats = np.log(repeats)
        period = WEEK_HOURS / scale

    else:
        repeat_rows = np.empty(0, dtype=np.int64)
        repeats = log_repeats = np.empty(0)
        period = 0.

    def integrate(
        params: np.ndarray, log_rates: np.ndarray | None = None,
        *, gradient: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if trend:
            log_weights, mean_time = _trend_weights(
                params[tr][0], times, durations, repeat_rows, repeats,
                log_repeats, period, log_hours, gradient=gradient,
            )

        else:
            log_weights = (
                log_hours.copy()
                if calendar or n_cuts
                else log_hours
            )

        if calendar:
            log_weights += params[cal][weekdays] + params[cal][7 + hour_indices]

        if n_cuts:
            log_weights += np.r_[0., params[cp]][regimes]

        # Grouped logsumexp over exposure segments.
        peak = np.full(n_dimensions, -np.inf)
        np.maximum.at(peak, interval_dimensions, log_weights)
        weights = np.exp(log_weights - peak[interval_dimensions])
        sums = np.bincount(
            interval_dimensions,
            weights=weights,
            minlength=n_dimensions,
        )
        log_totals = peak + np.log(sums)
        counts = (
            totals
            if log_rates is None
            else np.exp(log_rates + log_totals)
        )

        if not gradient:
            return log_totals, np.empty(0), counts

        expected = weights * (counts / sums)[interval_dimensions]

        gradient = np.zeros_like(params)

        if calendar:
            gradient[cal] += np.r_[
                np.bincount(weekdays, weights=expected, minlength=7),
                np.bincount(hour_indices, weights=expected, minlength=24),
            ]

        if trend:
            gradient[tr] += expected @ mean_time

        if n_cuts:
            gradient[cp] += np.bincount(
                regimes,
                weights=expected,
                minlength=n_cuts + 1,
            )[1:]

        return log_totals, gradient, counts

    return integrate, origin, scale


def prepare_deterministic(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    n_dimensions: int,
    *,
    calendar: bool = False,
    trend: bool = False,
    changepoints: np.ndarray | None = None,
    regularization: float = 1.0,
    design: BaselineDesign | None = None,
) -> tuple[
    Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray]],
    np.ndarray, np.datetime64, float,
]:
    totals = np.bincount(event_dimensions, minlength=n_dimensions)

    integrate, origin, scale = prepare_baseline_integral(
        starts, ends,
        interval_dimensions, totals,
        calendar=calendar, trend=trend,
        changepoints=changepoints,
        design=design,
    )
    n_cuts = 0 if changepoints is None else len(changepoints)
    cal, tr, cp = parameter_slices(calendar, trend, n_cuts)
    if design is not None:
        values, _ = design.matrices(timestamps)
        observed = np.asarray(values.sum(axis=0)).ravel()

    else:
        observed = np.zeros(cp.stop)

        if calendar:
            bins = np.bincount(
                weekly_hour_index(timestamps),
                minlength=WEEK_HOURS,
            ).reshape(7, 24)
            observed[cal] = np.r_[bins.sum(axis=1), bins.sum(axis=0)]

        if trend:
            observed[tr] = elapsed_hours(timestamps, origin).sum() / scale

        if n_cuts:
            regimes = changepoint_index(timestamps, changepoints)
            observed[cp] = np.bincount(regimes, minlength=n_cuts + 1)[1:]

    def evaluate(params: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        log_totals, gradient, _ = integrate(params, None)
        gradient -= observed
        loss = totals @ log_totals - observed @ params

        if design is not None:
            penalty, penalty_gradient = design.penalty(params)
            loss += penalty
            gradient += penalty_gradient

        else:
            gradient[cal] += regularization * params[cal]
            loss += regularization / 2 * (params[cal] @ params[cal])

        return float(loss), gradient, log_totals

    return evaluate, totals, origin, scale


def fit_deterministic(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    n_dimensions: int,
    *,
    calendar: bool = False,
    trend: bool = False,
    changepoints: np.ndarray | None = None,
    regularization: float = 1.0,
    design: BaselineDesign | None = None,
) -> DeterministicFit:
    if (
        design is None
        and not calendar
        and not trend
        and (changepoints is None or not len(changepoints))
    ):
        totals = np.bincount(event_dimensions, minlength=n_dimensions)
        hours = np.bincount(
            interval_dimensions, weights=(ends - starts) / np.timedelta64(1, "h"),
            minlength=n_dimensions,
        )
        rates = fit_baseline(totals, hours)
        ll = np.sum(xlogy(totals, rates) - totals)
        return DeterministicFit(
            rates, np.empty(0), float(ll),
            starts.min(), 1., None,
        )

    evaluate, totals, origin, scale = prepare_deterministic(
        timestamps, event_dimensions, starts, ends, interval_dimensions,
        n_dimensions, calendar=calendar, trend=trend, changepoints=changepoints,
        regularization=regularization,
        design=design,
    )
    cal, _, cp = parameter_slices(
        calendar, trend,
        0
        if changepoints is None
        else len(changepoints),
    )
    params = np.zeros(cp.stop if design is None else design.size)
    result = minimize(
        lambda p: evaluate(p)[:2],
        params,
        jac=True,
        method="L-BFGS-B",
    )

    if not result.success or not np.isfinite(result.fun):
        raise ConvergenceError("Deterministic estimation failed:", (result,))

    params = result.x

    loss, _, log_totals = evaluate(params)
    # Restore omitted constants and exclude the L2 penalty from the likelihood.
    ll = xlogy(totals, totals).sum() - totals.sum() - loss
    ll += (
        regularization / 2 * (params[cal] @ params[cal])
        if design is None else design.penalty(params)[0]
    )
    rates = np.exp(
        np.log(
            totals,
            where=totals > 0,
            out=np.full(n_dimensions, -np.inf),
        )
        - log_totals
    )

    return DeterministicFit(rates, params, float(ll), origin, scale, result)
