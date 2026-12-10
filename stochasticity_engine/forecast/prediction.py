from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from numbers import Integral
from typing import TYPE_CHECKING, NamedTuple
from warnings import catch_warnings, simplefilter

import numpy as np
import xarray as xr
from scipy.linalg import expm

from stochasticity_engine.core.parameters import parameter_slices
from stochasticity_engine.forecast.simulation import simulate_arrivals
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.inference.process import ProcessFit
from stochasticity_engine.mechanisms.periodicity import weekly_hour_index
from stochasticity_engine.mechanisms.trend import elapsed_hours
from stochasticity_engine.utilities.timestamps import to_datetime64

if TYPE_CHECKING:
    from plotly.graph_objects import Figure


Timestamp = str | date | np.datetime64


class Forecast(NamedTuple):
    pmf: xr.DataArray
    hourly_pmf: xr.DataArray
    cdf: xr.DataArray
    arrival_intensity: xr.DataArray
    intensity: xr.DataArray
    mark_distribution: dict[str, xr.DataArray]
    n_simulations: int

    def plot(
        self,
        output: str | Sequence[str] | None = None,
        *,
        show: bool = True,
    ) -> dict[str, Figure]:
        from stochasticity_engine.analysis.plots import plot_forecast

        return plot_forecast(self, output, show=show)


class Future(NamedTuple):
    timestamps: np.ndarray
    boundaries: np.ndarray
    first: int
    baseline: np.ndarray
    slope: float
    q: np.ndarray
    initial_cdf: np.ndarray
    multipliers: np.ndarray
    alpha: np.ndarray
    beta: float
    terminal: np.ndarray
    support: np.ndarray
    batch_cdf: np.ndarray
    mean_sizes: np.ndarray
    batch_kind: int
    batch_parameter: np.ndarray
    interval_slopes: np.ndarray | None = None


def _timestamp(value: Timestamp) -> np.datetime64:
    try:
        with catch_warnings():
            simplefilter("error", UserWarning)
            timestamp = to_datetime64(value)

    except (TypeError, ValueError, UserWarning) as exc:
        raise ValueError("Forecast timestamps must be timezone-naive.") from exc

    if np.isnat(timestamp):
        raise ValueError("Forecast timestamps cannot be missing.")

    return timestamp


def prepare_future(
    fitted: ProcessFit,
    start: Timestamp,
    end: Timestamp,
    *,
    calendar: bool = False,
    trend: bool = False,
) -> Future:
    start, end = _timestamp(start), _timestamp(end)
    origin = fitted.observation_end

    if not origin <= start < end:
        raise ValueError("Forecast requires observation_end <= start < end.")

    # Include every calendar boundary, even in the unobserved forecast gap.
    hour = np.timedelta64(1, "h")
    grid_start = origin if calendar or trend else start
    first_hour = grid_start.astype("datetime64[h]") + hour
    hours = np.arange(first_hour, end.astype("datetime64[h]") + hour, hour)
    hours = hours[hours < end]
    timestamps = np.unique(np.r_[origin, start, hours, end])
    design = fitted.baseline_design

    if design is not None:
        timestamps = np.union1d(timestamps, design.boundaries(origin, end))

    first = int(np.searchsorted(timestamps, start))
    boundaries = elapsed_hours(timestamps, origin)
    temporal = fitted.temporal
    rates, params = temporal.rates, temporal.params
    n_dimensions = len(rates)
    interval_slopes = None

    if design is not None:
        values, slopes = design.matrices(timestamps)
        log_multiplier = values @ params
        interval_slopes = slopes[:-1] @ params
        slope = 0.

    else:
        cal, tr, cp = parameter_slices(calendar, trend, 0)
        log_multiplier = np.zeros(len(timestamps))

        if calendar:
            weekdays, hours = np.divmod(weekly_hour_index(timestamps), 24)
            log_multiplier += params[cal][weekdays] + params[cal][7 + hours]

        slope = 0.

        if trend:
            slope = float(params[tr][0] / temporal.trend_scale_hours)
            log_multiplier += slope * elapsed_hours(timestamps, temporal.origin)

        if len(params) > cp.stop:
            # All fitted changepoints precede the forecast, so the last regime persists.
            log_multiplier += params[-1]

    baseline = np.exp(log_multiplier)[:, None] * rates

    if isinstance(temporal, LatentFit):
        q = temporal.generator
        initial = temporal.filtered_states[-1]
        multipliers = temporal.multipliers

    else:
        q = np.zeros((1, 1))
        initial = multipliers = np.ones(1)

    alpha = getattr(temporal, "alpha", None)

    if alpha is None:
        alpha = np.zeros(n_dimensions)
        beta = 0.
        terminal = np.zeros(n_dimensions)

    else:
        beta = temporal.beta
        terminal = temporal.terminal_excitation

    batch = fitted.batch
    support = np.ones(1, dtype=np.int64)
    probabilities = np.ones((n_dimensions, 1))
    batch_kind = 0
    batch_parameter = np.ones(n_dimensions)
    mean_sizes = np.ones(n_dimensions)

    if batch is not None:
        mean_sizes = batch.mean_sizes

        if batch.distribution == "empirical":
            support = batch.sizes
            probabilities = batch.probabilities

        else:
            batch_kind = 1 if batch.distribution == "geometric" else 2
            batch_parameter = batch.parameter
    batch_cdf = np.cumsum(probabilities, axis=1)
    batch_cdf[:, -1] = 1.
    initial_cdf = np.cumsum(initial)
    initial_cdf[-1] = 1.

    if not np.all(np.isfinite(baseline)):
        raise FloatingPointError("Non-finite forecast baseline.")

    return Future(
        timestamps, boundaries, first, baseline, slope,
        q, initial_cdf, multipliers, alpha, beta, terminal,
        support, batch_cdf, mean_sizes, batch_kind, batch_parameter, interval_slopes,
    )


def _path(future: Future, rng: np.random.Generator, max_arrivals: int):
    return simulate_arrivals(
        future.boundaries, future.baseline, future.slope,
        future.q, future.initial_cdf, future.multipliers,
        future.alpha, future.beta, future.terminal,
        future.support, future.batch_cdf,
        future.boundaries[future.first], rng, max_arrivals,
        future.batch_kind, future.batch_parameter, future.interval_slopes,
    )


def _validate_limit(value: int, name: str) -> None:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def simulate_process(
    fitted: ProcessFit,
    start: Timestamp,
    end: Timestamp,
    *,
    calendar: bool = False,
    trend: bool = False,
    seed: int | None = None,
    max_arrivals: int = 100_000,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    _validate_limit(max_arrivals, "max_arrivals")
    future = prepare_future(
        fitted, start, end,
        calendar=calendar, trend=trend,
    )
    rng = np.random.default_rng(seed)
    path = _path(future, rng, max_arrivals)
    dims = np.repeat(path.dimensions, path.sizes)
    states = np.repeat(path.states, path.sizes)
    # Quantize only for output; thinning uses continuous elapsed hours.
    origin = future.timestamps[0].astype("datetime64[ns]")

    if (future.timestamps.astype("datetime64[ns]") != future.timestamps).any():
        raise ValueError("Simulation timestamps must be representable in nanoseconds.")

    offsets = np.floor(path.times * 3.6e12).astype("timedelta64[ns]")
    timestamps = np.repeat(origin + offsets, path.sizes)
    timestamps = np.clip(
        timestamps,
        future.timestamps[future.first],
        future.timestamps[-1] - np.timedelta64(1, "ns"),
    )
    marks = {}

    for name, distribution in fitted.marks.items():
        probabilities = distribution.probabilities
        rows = (
            probabilities[states, dims]
            if probabilities.ndim == 3
            else probabilities[dims]
        )
        cumulative = np.cumsum(rows, axis=1)
        cumulative[:, -1] = 1.
        codes = (rng.random(len(dims))[:, None] >= cumulative).sum(axis=1)
        marks[name] = np.asarray(distribution.categories)[codes]

    return timestamps, dims, marks


def expected_intensity(future: Future) -> np.ndarray:
    # E[H]' = (A diag(E[B]) - beta I) E[H] + A diag(E[B]) E[baseline].
    q, alpha = future.q, future.alpha
    n_states, n_dimensions = len(q), len(alpha)
    p = np.diff(np.r_[0., future.initial_cdf])
    excitation = future.terminal.copy()
    branching = alpha * future.mean_sizes
    output = np.empty_like(future.baseline)
    excited = bool(np.any(alpha))
    cross = alpha.ndim == 2

    if excited:
        size = n_states + (n_dimensions if cross else 1)
        matrix = np.zeros((size, size))

        if cross:
            matrix[n_states:, n_states:] = (
                branching - future.beta * np.eye(n_dimensions)
            )

    for i, rates in enumerate(future.baseline):
        output[i] = rates * (p @ future.multipliers) + excitation

        if i == len(output) - 1:
            break

        duration = future.boundaries[i + 1] - future.boundaries[i]

        if excited:
            slope = future.slope if future.interval_slopes is None else future.interval_slopes[i]
            matrix[:n_states, :n_states] = q.T + slope * np.eye(n_states)

        if excited and cross:
            matrix[n_states:, :n_states] = np.outer(
                branching @ rates, future.multipliers,
            )
            state = expm(matrix * duration) @ np.r_[p, excitation]
            excitation = state[n_states:]

        elif excited:
            # Self-excitation needs only a (K+1)-dimensional system per dimension.
            for d in range(n_dimensions):
                matrix[-1, :n_states] = (
                    branching[d] * rates[d] * future.multipliers
                )
                matrix[-1, -1] = branching[d] - future.beta
                excitation[d] = (
                    expm(matrix * duration)[-1] @ np.r_[p, excitation[d]]
                )

        else:
            excitation *= np.exp(-future.beta * duration)

        p = p @ expm(q * duration)
        p /= p.sum()

    return output[future.first:]


def predict_process(
    fitted: ProcessFit,
    start: Timestamp,
    end: Timestamp,
    *,
    calendar: bool = False,
    trend: bool = False,
    n_simulations: int = 1000,
    seed: int | None = None,
    max_arrivals: int = 100_000,
) -> Forecast:
    _validate_limit(n_simulations, "n_simulations")
    _validate_limit(max_arrivals, "max_arrivals")
    future = prepare_future(
        fitted, start, end,
        calendar=calendar, trend=trend,
    )
    times = future.timestamps[future.first:]
    # Numerical integration knots must not introduce extra hourly output bins.
    output_rows = times == times.astype("datetime64[h]")
    output_rows[[0, -1]] = True
    times = times[output_rows]
    edges = future.boundaries[future.first:][output_rows]
    rng = np.random.default_rng(seed)
    counts = np.zeros(n_simulations, dtype=np.int64)
    hourly = np.zeros((n_simulations, len(times) - 1), dtype=np.int64)
    first_arrivals = np.full(n_simulations, np.inf)
    first_states = np.zeros((len(future.q), len(fitted.dimensions)))

    for i in range(n_simulations):
        path = _path(future, rng, max_arrivals)
        counts[i] = path.sizes.sum()
        bins = np.searchsorted(edges, path.times, side="right") - 1
        np.add.at(hourly[i], bins, path.sizes)

        if len(path.times):
            first_arrivals[i] = path.times[0]
            first_states[path.states[0], path.dimensions[0]] += 1

    # Sparse observed count support avoids allocation proportional to the largest batch.
    support, frequencies = np.unique(np.r_[0, counts], return_counts=True)
    frequencies[0] -= 1
    pmf = xr.DataArray(
        frequencies / n_simulations, dims=("count",),
        coords={"count": support},
    )
    support = np.unique(np.r_[0, hourly.ravel()])
    frequencies = np.zeros((len(times) - 1, len(support)))
    np.add.at(
        frequencies,
        (np.arange(len(times) - 1)[None, :], np.searchsorted(support, hourly)),
        1,
    )
    hourly_pmf = xr.DataArray(
        frequencies / n_simulations, dims=("hour", "count"),
        coords={"hour": times[:-1], "count": support},
    )
    cdf = xr.DataArray(
        np.searchsorted(
            np.sort(first_arrivals), edges, side="left",
        ) / n_simulations,
        dims=("time",), coords={"time": times},
    )
    dimensions = np.asarray(fitted.dimensions, dtype=object)
    arrival_intensity = xr.DataArray(
        expected_intensity(future)[output_rows], dims=("time", "dimension"),
        coords={"time": times, "dimension": dimensions},
        attrs={"units": "arrivals/hour"},
    )
    intensity = arrival_intensity * future.mean_sizes
    intensity.attrs = {"units": "occurrences/hour"}
    mark_distribution = {}
    total = first_states.sum()

    for name, distribution in fitted.marks.items():
        probabilities = distribution.probabilities
        joint = (
            np.einsum("sd,sdc->dc", first_states, probabilities)
            if probabilities.ndim == 3
            else first_states.sum(axis=0)[:, None] * probabilities
        )
        mark_distribution[name] = xr.DataArray(
            (
                joint / total
                if total
                else np.full_like(joint, np.nan)
            ),
            dims=("dimension", "category"),
            coords={"dimension": dimensions, "category": list(distribution.categories)},
        )

    return Forecast(
        pmf, hourly_pmf, cdf, arrival_intensity, intensity,
        mark_distribution, n_simulations,
    )
