from __future__ import annotations

from calendar import day_abbr, month_abbr
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.special import exprel

from stochasticity_engine.mechanisms.periodicity import weekly_hour_index
from stochasticity_engine.mechanisms.trend import (
    NonlinearTrend,
    elapsed_hours,
    nonlinear_basis,
    nonlinear_grid,
    nonlinear_labels,
)
from stochasticity_engine.specifications import (
    Calendar,
    CappedLinearTrend,
    ChangePoint,
    LinearTrend,
    PiecewiseLinearTrend,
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

        if any(not origin < t < end for t in design.trend_dates):
            raise ValueError("Trend knots and cap must lie inside the observation span.")

        if (
            changepoints is not None and changepoints.effect in ("slope", "both")
            and any(a == b for a in design.trend_dates for b in changepoints.dates)
            and isinstance(trend, PiecewiseLinearTrend)
        ):
            raise ValueError("Trend knots and slope changepoints must not overlap.")

        return design

    @property
    def components(self) -> tuple[str, ...]:
        return () if self.periodicity is None else tuple(self.periodicity.components)

    @property
    def trend_dates(self) -> tuple[np.datetime64, ...]:
        if isinstance(self.trend, PiecewiseLinearTrend):
            return tuple(self.trend.knots)

        if isinstance(self.trend, CappedLinearTrend):
            return (self.trend.cap,)

        return ()

    @property
    def cuts(self) -> tuple[np.datetime64, ...]:
        return () if self.changepoints is None else tuple(self.changepoints.dates)

    @property
    def has_level(self) -> bool:
        return self.changepoints is not None and self.changepoints.effect in ("level", "both")

    @property
    def has_slope(self) -> bool:
        return self.changepoints is not None and self.changepoints.effect in ("slope", "both")

    @cached_property
    def labels(self) -> tuple[tuple[str, str], ...]:
        groups = {
            "weekday": tuple(day_abbr),
            "hour": tuple(f"{h:02d}:00" for h in range(24)),
            "weekhour": tuple(f"{d} {h:02d}:00" for d in day_abbr for h in range(24)),
            "month": tuple(month_abbr)[1:],
        }
        labels = [(c, label) for c in self.components for label in groups[c]]

        if isinstance(self.trend, NonlinearTrend):
            labels.extend(("trend", label) for label in nonlinear_labels(self.trend))

        elif self.trend is not None:
            label = (
                f"slope until {self.trend.cap}"
                if isinstance(self.trend, CappedLinearTrend)
                else "initial slope"
            )
            labels.append(("trend", label))

            if isinstance(self.trend, PiecewiseLinearTrend):
                labels.extend(("trend", f"slope change: {t}") for t in self.trend_dates)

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
        return self.size - len(self.components)

    @property
    def varying(self) -> bool:
        return self.trend is not None or self.has_slope

    def boundaries(self, start: np.datetime64, end: np.datetime64) -> np.ndarray:
        """Interior boundaries where a basis value jumps or its slope changes."""
        dates = (*self.cuts, *self.trend_dates)
        dtype = np.result_type(start.dtype, end.dtype, *(t.dtype for t in dates))
        edges = [np.array(dates, dtype=dtype)]
        components = self.components
        unit = "h" if set(components) & {"hour", "weekhour"} else "D" if "weekday" in components else None

        if unit is not None:
            step = np.timedelta64(1, unit)
            edges.append(np.arange(start.astype(f"datetime64[{unit}]") + step, end.astype(f"datetime64[{unit}]") + step, step))

        if "month" in components:
            step = np.timedelta64(1, "M")
            edges.append(np.arange(start.astype("datetime64[M]") + step, end.astype("datetime64[M]") + step, step))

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
        indices = {"weekday": weekly // 24, "hour": weekly % 24, "weekhour": weekly,
                   "month": timestamps.astype("datetime64[M]").astype(np.int64) % 12}
        values, slopes = [], []

        for component in self.components:
            shape = n, CALENDAR_SIZES[component]
            values.append(csr_matrix((np.ones(n), (rows, indices[component])), shape=shape))
            slopes.append(csr_matrix(shape))

        def append(value, slope):
            values.append(csr_matrix(np.asarray(value, dtype=float).reshape(n, 1)))
            slopes.append(csr_matrix(np.asarray(slope, dtype=float).reshape(n, 1)))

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
            append(np.minimum(time, cap), (timestamps < self.trend.cap) / self.scale)

        elif self.trend is not None:
            append(time, np.full(n, 1 / self.scale))

            if isinstance(self.trend, PiecewiseLinearTrend):
                for knot in self.trend_dates:
                    append(np.maximum(elapsed_hours(timestamps, knot), 0.) / self.scale,
                           (timestamps >= knot) / self.scale)

        if self.has_level:
            for cut in self.cuts:
                append(timestamps >= cut, np.zeros(n))

        if self.has_slope:
            for cut in self.cuts:
                append(np.maximum(elapsed_hours(timestamps, cut), 0.) / self.scale,
                       (timestamps >= cut) / self.scale)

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
            difference = eye - np.roll(eye, 1, axis=1)
            matrix[block, block] = self.periodicity.regularization * eye + self.periodicity.smoothing * (difference.T @ difference)
            cursor += k

        for i, (group, _) in enumerate(self.labels[cursor:], cursor):
            matrix[i, i] = self.trend.regularization if group == "trend" else self.changepoints.regularization

        return matrix

    def penalty(self, params: np.ndarray) -> tuple[float, np.ndarray]:
        gradient = self.precision @ params

        return float(params @ gradient / 2), gradient

    def segments(
        self, starts: np.ndarray, ends: np.ndarray, dimensions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split only exposed intervals, preserving half-open boundaries."""
        left, right, dims = [], [], []

        for start, end, dimension in zip(starts, ends, dimensions):
            edges = np.r_[start, self.boundaries(start, end), end]
            left.append(edges[:-1])
            right.append(edges[1:])
            dims.append(np.full(len(edges) - 1, dimension, dtype=np.int64))

        return np.concatenate(left), np.concatenate(right), np.concatenate(dims)


def extended_baseline(
    periodicity: Calendar | None,
    trend: LinearTrend | None,
    changepoints: ChangePoint | None,
) -> bool:
    return (
        (periodicity is not None and (periodicity.components != ("weekday", "hour") or periodicity.smoothing != 0))
        or (trend is not None and (type(trend) is not LinearTrend or trend.regularization != 0))
        or (changepoints is not None and (changepoints.effect != "level" or changepoints.regularization != 0))
    )


def log_exprel(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.) + np.log(exprel(-np.abs(x)))


def mean_fraction(x: np.ndarray) -> np.ndarray:
    # Derivative of log(exprel(x)), evaluated stably at zero and both tails.
    a = np.abs(x)
    small = a < .01
    out = np.empty_like(x)
    z = x[small]
    out[small] = .5 + z / 12 - z**3 / 720 + z**5 / 30240
    z = a[~small]
    lower = 1 / z - np.exp(-z) / (-np.expm1(-z))
    out[~small] = np.where(x[~small] > 0, 1 - lower, lower)

    return out


def prepare_design_integral(
    design: BaselineDesign,
    starts: np.ndarray,
    ends: np.ndarray,
    dimensions: np.ndarray,
    totals: np.ndarray,
):
    starts, ends, dimensions = design.segments(starts, ends, dimensions)
    hours = elapsed_hours(ends, starts)
    values, slopes = design.matrices(starts)
    log_hours = np.log(hours)

    def integrate(
        params: np.ndarray, log_rates: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        change = (slopes @ params) * hours
        log_weights = log_hours + values @ params + log_exprel(change)
        peak = np.full(len(totals), -np.inf)
        np.maximum.at(peak, dimensions, log_weights)
        weights = np.exp(log_weights - peak[dimensions])
        sums = np.bincount(dimensions, weights=weights, minlength=len(totals))
        log_totals = peak + np.log(sums)
        counts = totals if log_rates is None else np.exp(log_rates + log_totals)
        expected = weights * (counts / sums)[dimensions]
        gradient = values.T @ expected + slopes.T @ (expected * hours * mean_fraction(change))

        return log_totals, gradient, counts

    return integrate, design.origin, design.scale
