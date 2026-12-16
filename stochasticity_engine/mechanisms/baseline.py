from __future__ import annotations

from calendar import day_abbr, month_abbr
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import csr_matrix, hstack

from stochasticity_engine.core._types import BaselineIntegral
from stochasticity_engine.core.specifications import (
    Calendar,
    CappedLinearTrend,
    ChangePoint,
    LinearTrend,
    PiecewiseLinearTrend,
)
from stochasticity_engine.mechanisms.changepoints import split_exposure
from stochasticity_engine.mechanisms.computation import (
    integrate_design,
    log_exprel,
    mean_fraction,
)
from stochasticity_engine.mechanisms.periodicity import (
    WEEK_HOURS,
    calendar_exposure,
    weekly_hour_index,
)
from stochasticity_engine.mechanisms.trend import (
    NonlinearTrend,
    elapsed_hours,
    nonlinear_basis,
    nonlinear_grid,
    nonlinear_labels,
)

CALENDAR_SIZES = {"weekday": 7, "hour": 24, "weekhour": 168, "month": 12}


@dataclass(frozen=True)
class BaselineDesign:
    """Training-anchored basis for piecewise log-linear integration."""

    origin: np.datetime64
    scale: float
    periodicity: Calendar | None
    trend: LinearTrend | None
    changepoints: ChangePoint | None

    @classmethod
    def create(
        cls,
        starts: np.ndarray,
        ends: np.ndarray,
        periodicity: Calendar | None,
        trend: LinearTrend | None,
        changepoints: ChangePoint | None,
    ) -> BaselineDesign:
        origin, end = starts.min(), ends.max()
        scale = float(elapsed_hours(end, origin))
        design = cls(origin, scale, periodicity, trend, changepoints)

        if any(
            not origin < t < end
            for t in design.trend_dates
        ):
            raise ValueError(
                "Trend knots and cap must lie inside the observation span.",
            )

        if (
            changepoints is not None
            and changepoints.effect in ("slope", "both")
            and any(
                a == b
                for a in design.trend_dates
                for b in changepoints.dates
            )
            and isinstance(trend, PiecewiseLinearTrend)
        ):
            raise ValueError(
                "Trend knots and slope changepoints must not overlap.",
            )

        return design

    @property
    def components(self) -> tuple[str, ...]:
        return () if self.periodicity is None else tuple(
            self.periodicity.components,
        )

    @property
    def trend_dates(self) -> tuple[np.datetime64, ...]:
        if isinstance(self.trend, PiecewiseLinearTrend):
            return tuple(self.trend.knots)

        if isinstance(self.trend, CappedLinearTrend):
            return (self.trend.cap,)

        return ()

    @property
    def cuts(self) -> tuple[np.datetime64, ...]:
        return () if self.changepoints is None else tuple(
            self.changepoints.dates,
        )

    @property
    def has_level(self) -> bool:
        return (
            self.changepoints is not None
            and self.changepoints.effect in ("level", "both")
        )

    @property
    def has_slope(self) -> bool:
        return (
            self.changepoints is not None
            and self.changepoints.effect in ("slope", "both")
        )

    @cached_property
    def labels(self) -> tuple[tuple[str, str], ...]:
        groups = {
            "weekday": tuple(day_abbr),
            "hour": tuple(f"{h:02d}:00" for h in range(24)),
            "weekhour": tuple(
                f"{d} {h:02d}:00"
                for d in day_abbr
                for h in range(24)
            ),
            "month": tuple(month_abbr)[1:],
        }
        labels = [
            (c, label)
            for c in self.components
            for label in groups[c]
        ]

        if isinstance(self.trend, NonlinearTrend):
            labels.extend(
                ("trend", label)
                for label in nonlinear_labels(self.trend,)
            )

        elif self.trend is not None:
            label = (
                f"slope until {self.trend.cap}"
                if isinstance(self.trend, CappedLinearTrend)
                else "initial slope"
            )
            labels.append(("trend", label))

            if isinstance(self.trend, PiecewiseLinearTrend):
                labels.extend(
                    ("trend", f"slope change: {t}")
                    for t in self.trend_dates
                )

        if self.has_level:
            labels.extend(("level change", str(t)) for t in self.cuts)

        if self.has_slope:
            labels.extend(("slope change", str(t)) for t in self.cuts)

        return tuple(labels)

    @property
    def size(self) -> int:
        return len(self.labels)

    @property
    def n_parameters(self) -> int:
        # Each calendar component has one redundant level offset
        # that can be absorbed into the reference intensity.
        return self.size - len(self.components)

    @property
    def varying(self) -> bool:
        return self.trend is not None or self.has_slope

    def boundaries(
        self,
        start: np.datetime64,
        end: np.datetime64,
    ) -> np.ndarray:
        """Interior boundaries where a basis value jumps or its slope changes."""
        dates = (*self.cuts, *self.trend_dates)
        dtype = np.result_type(
            start.dtype,
            end.dtype,
            *(t.dtype for t in dates),
        )

        edges = [np.array(dates, dtype=dtype)]
        components = self.components
        unit = (
            "h"
            if set(components) & {"hour", "weekhour"}
            else "D"
            if "weekday" in components
            else None
        )

        if unit is not None:
            step = np.timedelta64(1, unit)
            edges.append(np.arange(
                start.astype(f"datetime64[{unit}]") + step,
                end.astype(f"datetime64[{unit}]") + step,
                step,
            ))

        if "month" in components:
            step = np.timedelta64(1, "M")
            edges.append(np.arange(
                start.astype("datetime64[M]") + step,
                end.astype("datetime64[M]") + step,
                step,
            ))

        if isinstance(self.trend, NonlinearTrend):
            edges.append(nonlinear_grid(
                self.trend,
                self.origin,
                self.scale,
                start,
                end,
            ))

        # Use the input/cut precision, never cast a sub-hour knot to hours.
        all_edges = np.concatenate(edges)

        return np.unique(all_edges[(all_edges > start) & (all_edges < end)])

    def matrices(self, timestamps: np.ndarray) -> tuple[csr_matrix, csr_matrix]:
        """Basis values and right derivatives per hour, evaluated at left boundaries."""
        n = len(timestamps)
        rows = np.arange(n)
        weekly = weekly_hour_index(timestamps)

        indices = {
            "weekday": weekly // 24,
            "hour": weekly % 24,
            "weekhour": weekly,
            "month": timestamps.astype("datetime64[M]").astype(np.int64) % 12,
        }
        values, slopes = [], []

        for component in self.components:
            shape = n, CALENDAR_SIZES[component]
            values.append(csr_matrix(
                (np.ones(n), (rows, indices[component])),
                shape=shape,
            ))
            slopes.append(csr_matrix(shape))

        def append(value: np.ndarray, slope: np.ndarray) -> None:
            values.append(
                csr_matrix(
                    np.asarray(value, dtype=float)
                    .reshape(n, 1)
                )
            )
            slopes.append(
                csr_matrix(
                    np.asarray(slope, dtype=float)
                    .reshape(n, 1)
                )
            )

        time = elapsed_hours(timestamps, self.origin) / self.scale

        if isinstance(self.trend, NonlinearTrend):
            basis, derivatives = nonlinear_basis(
                self.trend,
                self.origin,
                self.scale,
                timestamps,
            )
            values.append(csr_matrix(basis))
            slopes.append(csr_matrix(derivatives))

        elif isinstance(self.trend, CappedLinearTrend):
            cap = float(elapsed_hours(self.trend.cap, self.origin)) / self.scale
            append(
                np.minimum(time, cap),
                (timestamps < self.trend.cap) / self.scale,
            )

        elif self.trend is not None:
            append(time, np.full(n, 1 / self.scale))

            if isinstance(self.trend, PiecewiseLinearTrend):
                for knot in self.trend_dates:
                    append(
                        np.maximum(
                            elapsed_hours(timestamps, knot),
                            0.,
                        ) / self.scale,
                        (timestamps >= knot) / self.scale,
                    )

        if self.has_level:
            for cut in self.cuts:
                append(timestamps >= cut, np.zeros(n))

        if self.has_slope:
            for cut in self.cuts:
                append(
                    np.maximum(elapsed_hours(timestamps, cut), 0.) / self.scale,
                    (timestamps >= cut) / self.scale,
                )

        if not values:
            return csr_matrix((n, 0)), csr_matrix((n, 0))

        return hstack(values, format="csr"), hstack(slopes, format="csr")

    @cached_property
    def precision(self) -> np.ndarray:
        matrix = np.zeros((self.size, self.size))
        cursor = 0

        for component in self.components:
            k = CALENDAR_SIZES[component]
            block = slice(cursor, cursor + k)
            eye = np.eye(k)

            # Cyclic first differences penalize adjacent coefficient changes,
            # including the transition from the final category to the first.
            difference = eye - np.roll(eye, 1, axis=1)
            matrix[block, block] = (
                self.periodicity.regularization * eye
                + self.periodicity.smoothing * (difference.T @ difference)
            )
            cursor += k

        for i, (group, _) in enumerate(self.labels[cursor:], cursor):
            matrix[i, i] = (
                self.trend.regularization
                if group == "trend"
                else self.changepoints.regularization
            )

        return matrix

    def penalty(self, params: np.ndarray) -> tuple[float, np.ndarray]:
        gradient = self.precision @ params

        return float(params @ gradient / 2), gradient

    def segments(
        self,
        starts: np.ndarray,
        ends: np.ndarray,
        dimensions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split only exposed intervals, preserving half-open boundaries."""
        left, right, dims = [], [], []

        for start, end, dimension in zip(starts, ends, dimensions):
            edges = np.r_[start, self.boundaries(start, end), end]
            left.append(edges[:-1])
            right.append(edges[1:])
            dims.append(np.full(len(edges) - 1, dimension, dtype=np.int64))

        return np.concatenate(left), np.concatenate(right), np.concatenate(dims)


def fit_baseline(
    event_counts: np.ndarray,
    exposure_hours: np.ndarray,
) -> np.ndarray:
    # Maximum likelihood estimate of constant Poisson intensity: lambda_d = N_d / T_d.
    return event_counts / exposure_hours


def parameter_slices(
    calendar: bool,
    trend: bool,
    n_changepoints: int,
) -> tuple[slice, slice, slice]:
    calendar_end = 31 if calendar else 0
    trend_end = calendar_end + int(trend)

    return (
        slice(0, calendar_end),
        slice(calendar_end, trend_end),
        slice(trend_end, trend_end + n_changepoints),
    )


def extended_baseline(
    periodicity: Calendar | None,
    trend: LinearTrend | None,
    changepoints: ChangePoint | None,
) -> bool:
    return (
        (
            periodicity is not None
            and (
                periodicity.components != ("weekday", "hour")
                or periodicity.smoothing != 0
            )
        )
        or (
            trend is not None
            and (
                type(trend) is not LinearTrend
                or trend.regularization != 0
            )
        )
        or (
            changepoints is not None
            and (
                changepoints.effect != "level"
                or changepoints.regularization != 0
            )
        )
    )


def prepare_design_integral(
    design: BaselineDesign,
    starts: np.ndarray,
    ends: np.ndarray,
    dimensions: np.ndarray,
    totals: np.ndarray,
) -> tuple[BaselineIntegral, np.datetime64, float]:
    # Precompute parameter-independent quantities once and retain them
    # in the integration closure for repeated objective evaluations.
    starts, ends, dimensions = design.segments(starts, ends, dimensions)
    hours = elapsed_hours(ends, starts)
    values, slopes = design.matrices(starts)
    log_hours = np.log(hours)

    def integrate(
        params: np.ndarray,
        log_rates: np.ndarray | None = None,
        *,
        gradient: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        log_totals, derivatives, counts = integrate_design(
            params,
            hours,
            log_hours,
            dimensions,
            totals,
            log_rates,
            values.data,
            values.indices,
            values.indptr,
            slopes.data,
            slopes.indices,
            slopes.indptr,
            gradient,
        )

        return log_totals, derivatives, totals if log_rates is None else counts

    return integrate, design.origin, design.scale


def _weekly_segments(
    starts: np.ndarray,
    ends: np.ndarray,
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


def _trend_weights(
    slope: float,
    starts: np.ndarray,
    durations: np.ndarray,
    repeat_rows: np.ndarray,
    repeats: np.ndarray,
    log_repeats: np.ndarray,
    period: float,
    log_hours: np.ndarray,
    *,
    gradient: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    change = slope * durations
    log_weights = log_hours + slope * starts + log_exprel(change)
    mean = (
        starts + durations * mean_fraction(change)
        if gradient
        else np.empty(0)
    )

    if repeat_rows.size:
        z = np.array(slope * period)
        nz = repeats * z
        # Sum exp(j*z), j=0,...,n-1, using a stable geometric series.
        log_weights[repeat_rows] += (
            log_repeats + log_exprel(nz) - log_exprel(z)
        )

        if gradient:
            mean[repeat_rows] += period * (
                repeats * mean_fraction(nz) - mean_fraction(z)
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
) -> tuple[BaselineIntegral, np.datetime64, float]:
    if design is not None:
        return prepare_design_integral(
            design,
            starts,
            ends,
            interval_dimensions,
            totals,
        )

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
            params: np.ndarray,
            log_rates: np.ndarray | None = None,
            *,
            gradient: bool = True,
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
                interval_dimensions * (n_cuts + 1) + regimes,
                return_inverse=True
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
        params: np.ndarray,
        log_rates: np.ndarray | None = None,
        *,
        gradient: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if trend:
            log_weights, mean_time = _trend_weights(
                params[tr][0], times, durations,
                repeat_rows, repeats,
                log_repeats, period, log_hours,
                gradient=gradient,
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
