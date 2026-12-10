from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite
from numbers import Integral
from typing import Literal
from warnings import catch_warnings, simplefilter

import numpy as np

from stochasticity_engine.utilities.timestamps import to_datetime64


class Mechanism:
    """Base type for stochastic mechanism specifications."""


@dataclass(frozen=True)
class Calendar(Mechanism):
    regularization: float = 1.
    components: Sequence[Literal["weekday", "hour", "weekhour", "month"]] = ("weekday", "hour")
    smoothing: float = 0.

    def __post_init__(self) -> None:
        _validate_regularization(self.regularization, "Calendar regularization")
        _validate_regularization(self.smoothing, "Calendar smoothing")

        components = (
            (self.components,)
            if isinstance(self.components, str)
            else tuple(self.components)
        )
        order = ("weekday", "hour", "weekhour", "month")
        unique = set(components)

        if (
            not components
            or not unique.issubset(order)
            or len(unique) != len(components)
        ):
            raise ValueError(
                "Calendar components must be distinct weekday, hour, weekhour or month entries."
            )

        if "weekhour" in components and set(components) & {"weekday", "hour"}:
            raise ValueError("weekhour already includes weekday and hour effects.")

        object.__setattr__(
            self,
            "components",
            tuple(c for c in order if c in components),
        )


@dataclass(frozen=True)
class LinearTrend(Mechanism):
    regularization: float = 0.

    def __post_init__(self) -> None:
        _validate_regularization(self.regularization, "Trend regularization")


@dataclass(frozen=True, kw_only=True)
class PiecewiseLinearTrend(LinearTrend):
    knots: Sequence[str | date | np.datetime64]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "knots",
            _ordered_dates(self.knots, "Trend knots")
        )


@dataclass(frozen=True, kw_only=True)
class CappedLinearTrend(LinearTrend):
    cap: str | date | np.datetime64

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "cap",
            _ordered_dates((self.cap,), "Trend cap")[0]
        )


@dataclass(frozen=True, kw_only=True)
class _NonlinearTrend(LinearTrend):
    tolerance: float = 1e-4

    def __post_init__(self) -> None:
        super().__post_init__()

        if not isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("Trend tolerance must be finite and positive.")


@dataclass(frozen=True, kw_only=True)
class PolynomialTrend(_NonlinearTrend):
    """Polynomial log intensity in normalized elapsed time."""

    degree: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()

        if (
            isinstance(self.degree, bool)
            or not isinstance(self.degree, Integral)
            or not 2 <= self.degree <= 5
        ):
            raise ValueError("Polynomial degree must be an integer from 2 to 5.")


@dataclass(frozen=True, kw_only=True)
class LogarithmicTrend(_NonlinearTrend):
    """Log-intensity effect proportional to log(1 + rate * time)."""

    rate: float = 1.

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_trend_rate(self.rate)


@dataclass(frozen=True, kw_only=True)
class SaturatingTrend(_NonlinearTrend):
    """Log-intensity effect proportional to 1 - exp(-rate * time)."""

    rate: float = 3.

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_trend_rate(self.rate)


def _validate_trend_rate(rate: float) -> None:
    if not isfinite(rate) or rate <= 0:
        raise ValueError("Trend rate must be finite and positive.")


@dataclass(frozen=True)
class ExponentialKernel(Mechanism):
    cross_excitation: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.cross_excitation, bool):
            raise TypeError("cross_excitation must be a boolean.")


@dataclass(frozen=True)
class MarkovChain(Mechanism):
    kind: Literal["ctmc"] = "ctmc"
    states: int = 2
    modulates: Sequence[Literal["baseline", "marks"]] = ("baseline",)
    mark_regularization: float = 1.
    maxiter: int = 1000

    def __post_init__(self) -> None:
        if self.kind != "ctmc":
            raise ValueError("Only continuous-time Markov chains are supported.")

        if not isinstance(self.states, Integral) or self.states < 2:
            raise ValueError("A Markov chain requires at least two states.")

        modulates = tuple(self.modulates)

        if (
            not modulates
            or set(modulates) - {"baseline", "marks"}
            or len(set(modulates)) != len(modulates)
        ):
            raise ValueError(
                "modulates must contain distinct baseline or marks entries."
            )

        if (
            not isfinite(self.mark_regularization)
            or self.mark_regularization < 0
        ):
            raise ValueError(
                "Mark regularization must be finite and nonnegative."
            )

        if not isinstance(self.maxiter, Integral) or self.maxiter < 1:
            raise ValueError("maxiter must be a positive integer.")

        object.__setattr__(self, "modulates", modulates)


@dataclass(frozen=True)
class BatchArrival(Mechanism):
    distribution: Literal["empirical", "geometric", "shifted_poisson"] = "empirical"
    support: Sequence[int] | None = None
    smoothing: float | None = None

    def __post_init__(self) -> None:
        if self.distribution not in ("empirical", "geometric", "shifted_poisson"):
            raise ValueError(
                f"Unknown batch-size distribution: {self.distribution!r}."
            )

        smoothing = self.smoothing

        if smoothing is None:
            smoothing = 0. if self.distribution == "empirical" else .5

        if not isfinite(smoothing) or smoothing < 0:
            raise ValueError("Batch smoothing must be finite and nonnegative.")

        object.__setattr__(self, "smoothing", float(smoothing))

        if self.support is not None:
            if self.distribution != "empirical":
                raise ValueError(
                    "Explicit batch support is only available for empirical distributions."
                )

            support = tuple(self.support)

            if (
                not support
                or any(
                    isinstance(b, bool)
                    or not isinstance(b, Integral)
                    or b < 1
                    for b in support
                )
                or len(set(support)) != len(support)
            ):
                raise ValueError("Batch support must contain distinct positive integers.")

            object.__setattr__(self, "support", tuple(sorted(map(int, support))))


@dataclass(frozen=True)
class ChangePoint(Mechanism):
    dates: Sequence[str | date | np.datetime64]
    effect: Literal["level", "slope", "both"] = "level"
    regularization: float = 0.

    def __post_init__(self) -> None:
        if self.effect not in ("level", "slope", "both"):
            raise ValueError("Changepoint effect must be level, slope or both.")

        _validate_regularization(self.regularization, "Changepoint regularization")
        object.__setattr__(
            self,
            "dates",
            _ordered_dates(self.dates, "Changepoints")
        )


def _validate_regularization(value: float, name: str) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")


def _ordered_dates(values: Sequence, name: str) -> tuple[np.datetime64, ...]:
    if isinstance(values, str) or not len(values):
        raise ValueError(
            f"Provide a nonempty sequence of {name.lower()} timestamps."
            )

    try:
        with catch_warnings():
            simplefilter("error", UserWarning)
            dates = tuple(to_datetime64(t) for t in values)

    except (TypeError, ValueError, UserWarning) as exc:
        raise ValueError(f"{name} must be timezone-naive timestamps.") from exc

    if any(np.isnat(t) for t in dates):
        raise ValueError(f"{name} cannot contain missing timestamps.")

    if any(a >= b for a, b in zip(dates, dates[1:])):
        raise ValueError(f"{name} must be strictly increasing.")

    return dates
