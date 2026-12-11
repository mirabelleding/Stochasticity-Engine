from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite
from numbers import Integral
from typing import get_args
from warnings import catch_warnings, simplefilter

import numpy as np

from stochasticity_engine.core._types import (
    BatchDistribution,
    CalendarComponent,
    ChangePointEffect,
    MarkovKind,
    MarkovModulation,
    Mechanism,
)
from stochasticity_engine.utilities.timestamps import to_datetime64


@dataclass(frozen=True)
class Calendar(Mechanism):
    """
    Calendar-dependent periodicity in the log-baseline intensity.

    Parameters
    ----------
    regularization : float, default=1.
        Nonnegative L2 penalty strength for calendar coefficients.
    components : str or sequence of str, default=("weekday", "hour")
        Distinct calendar components: "weekday", "hour", "weekhour" or
        "month". A weekhour component cannot be combined with weekday or hour.
    smoothing : float, default=0.
        Nonnegative cyclic first-difference penalty strength for adjacent
        coefficients within each component.
    """

    regularization: float = 1.
    components: Sequence[CalendarComponent] = ("weekday", "hour")
    smoothing: float = 0.

    def __post_init__(self) -> None:
        _validate_regularization(self.regularization, "Calendar regularization")
        _validate_regularization(self.smoothing, "Calendar smoothing")

        components = (
            (self.components,)
            if isinstance(self.components, str)
            else tuple(self.components)
        )
        order = get_args(CalendarComponent)
        unique = set(components)

        if (
            not components
            or not unique.issubset(order)
            or len(unique) != len(components)
        ):
            raise ValueError(
                f"Calendar components must be nonempty and distinct: {components!r}.\n"
                f"Available components: {', '.join(map(repr, order))}."
            )

        if "weekhour" in components and set(components) & {"weekday", "hour"}:
            raise ValueError(
                "weekhour already includes weekday and hour effects.",
            )

        object.__setattr__(
            self,
            "components",
            tuple(c for c in order if c in components),
        )


@dataclass(frozen=True)
class LinearTrend(Mechanism):
    """
    Linear log-baseline trend in normalized elapsed time.

    Parameters
    ----------
    regularization : float, default=0.
        Nonnegative L2 penalty strength for the trend coefficient.

    Notes
    -----
    Elapsed time is normalized by the training observation span. The same
    origin and scale are retained during evaluation and forecasting.
    """

    regularization: float = 0.

    def __post_init__(self) -> None:
        _validate_regularization(self.regularization, "Trend regularization")


@dataclass(frozen=True, kw_only=True)
class PiecewiseLinearTrend(LinearTrend):
    """
    Continuous piecewise-linear log-baseline trend.

    Parameters
    ----------
    regularization : float, default=0.
        Nonnegative L2 penalty strength for trend coefficients.
    knots : sequence of str, date or numpy.datetime64
        Nonempty, strictly increasing, timezone-naive knot timestamps.
        Knots must lie strictly inside the training observation span.

    Notes
    -----
    The trend changes slope at each knot without a discontinuity in level.
    """

    knots: Sequence[str | date | np.datetime64]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "knots",
            _ordered_dates(self.knots, "Trend knots"),
        )


@dataclass(frozen=True, kw_only=True)
class CappedLinearTrend(LinearTrend):
    """
    Linear log-baseline trend that becomes constant after a specified cap.

    Parameters
    ----------
    regularization : float, default=0.
        Nonnegative L2 penalty strength for the trend coefficient.
    cap : str, date or numpy.datetime64
        Timezone-naive timestamp strictly inside the training observation
        span, after which the trend contribution remains constant.
    """

    cap: str | date | np.datetime64

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "cap",
            _ordered_dates((self.cap,), "Trend cap")[0],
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
    """
    Polynomial log-baseline trend in normalized elapsed time.

    Parameters
    ----------
    regularization : float, default=0.
        Nonnegative L2 penalty strength for polynomial coefficients.
    tolerance : float, default=1e-4
        Positive numerical tolerance for piecewise-linear approximation
        of the trend basis.
    degree : int, default=2
        Polynomial degree, from two to five inclusive.
    """

    degree: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()

        if (
            isinstance(self.degree, bool)
            or not isinstance(self.degree, Integral)
            or not 2 <= self.degree <= 5
        ):
            raise ValueError(
                "Polynomial degree must be an integer from 2 to 5."
            )


@dataclass(frozen=True, kw_only=True)
class LogarithmicTrend(_NonlinearTrend):
    """
    Logarithmic log-baseline trend proportional to log(1 + rate * u).

    Parameters
    ----------
    regularization : float, default=0.
        Nonnegative L2 penalty strength for the trend coefficient.
    tolerance : float, default=1e-4
        Positive numerical tolerance for piecewise-linear approximation
        of the trend basis.
    rate : float, default=1.
        Positive shape parameter applied to normalized elapsed time u.
        Specified rather than estimated during fitting.
    """

    rate: float = 1.

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_trend_rate(self.rate)


@dataclass(frozen=True, kw_only=True)
class SaturatingTrend(_NonlinearTrend):
    """
    Saturating log-baseline trend proportional to 1 - exp(-rate * u).

    Parameters
    ----------
    regularization : float, default=0.
        Nonnegative L2 penalty strength for the trend coefficient.
    tolerance : float, default=1e-4
        Positive numerical tolerance for piecewise-linear approximation
        of the trend basis.
    rate : float, default=3.
        Positive saturation-rate parameter applied to normalized elapsed
        time u. Specified rather than estimated during fitting.
    """

    rate: float = 3.

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_trend_rate(self.rate)


def _validate_trend_rate(rate: float) -> None:
    if not isfinite(rate) or rate <= 0:
        raise ValueError("Trend rate must be finite and positive.")


@dataclass(frozen=True)
class ExponentialKernel(Mechanism):
    """
    Exponential historical excitation with a shared decay rate.

    Parameters
    ----------
    cross_excitation : bool, default=False
        If False, occurrences excite only their own dimension. If True,
        occurrences may excite all dimensions through a fitted amplitude
        matrix with target-by-source orientation.

    Notes
    -----
    Amplitudes and the shared decay rate are estimated subject to subcritical
    branching constraints, including expected batch sizes when applicable.
    """

    cross_excitation: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.cross_excitation, bool):
            raise TypeError("cross_excitation must be a boolean.")


@dataclass(frozen=True)
class MarkovChain(Mechanism):
    """
    Latent Markov modulation of temporal intensity and categorical marks.

    Parameters
    ----------
    kind : {"ctmc"}, default="ctmc"
        Latent dynamics. Currently supports continuous-time Markov chains.
    states : int, default=2
        Number of latent states, at least two.
    modulates : sequence of str, default=("baseline",)
        Nonempty, distinct modulation targets: "baseline", "marks" or both.
        Mark modulation requires observed categorical marks.
    mark_regularization : float, default=1.
        Nonnegative L2 penalty strength for state-dependent mark logits
        relative to their empirical reference logits.
    maxiter : int, default=1000
        Positive maximum number of numerical optimization iterations
        per initialization.

    Notes
    -----
    The chain evolves continuously through unexposed intervals. Latent
    baseline multipliers do not directly modulate historical excitation.
    """

    kind: MarkovKind = "ctmc"
    states: int = 2
    modulates: Sequence[MarkovModulation] = ("baseline",)
    mark_regularization: float = 1.
    maxiter: int = 1000

    def __post_init__(self) -> None:
        kinds = get_args(MarkovKind)

        if self.kind not in kinds:
            raise ValueError(
                f"Unknown Markov chain kind: {self.kind!r}.\n"
                f"Available kinds: {', '.join(map(repr, kinds))}."
            )

        if not isinstance(self.states, Integral) or self.states < 2:
            raise ValueError("A Markov chain requires at least two states.")

        modulates = tuple(self.modulates)
        options = get_args(MarkovModulation)

        if (
            not modulates
            or set(modulates) - set(options)
            or len(set(modulates)) != len(modulates)
        ):
            raise ValueError(
                f"modulates must contain nonempty, distinct entries: {modulates!r}.\n"
                f"Available modulations: {', '.join(map(repr, options))}."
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
    """
    Dimension-specific distribution of arrival multiplicities.

    Parameters
    ----------
    distribution : {"empirical", "geometric", "shifted_poisson"}, default="empirical"
        Distribution of positive integer batch sizes.
    support : sequence of int or None, default=None
        Distinct positive integer sizes for the empirical distribution.
        If omitted, support is inferred from observed batch sizes.
        Explicit support is not available for parametric distributions.
    smoothing : float or None, default=None
        Nonnegative smoothing strength. None resolves to zero for the
        empirical distribution and 0.5 for parametric distributions.

    Notes
    -----
    Occurrences with identical timestamps and dimensions form one arrival.
    Each occurrence contributes to historical excitation and mark likelihoods.
    """

    distribution: BatchDistribution = "empirical"
    support: Sequence[int] | None = None
    smoothing: float | None = None

    def __post_init__(self) -> None:
        distributions = get_args(BatchDistribution)

        if self.distribution not in distributions:
            available = ", ".join(map(repr, distributions))

            raise ValueError(
                f"Unknown batch-size distribution: {self.distribution!r}.\n"
                f"Available distributions: {available}."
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
                    "Explicit batch support is only available for empirical "
                    "distributions."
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
                raise ValueError(
                    "Batch support must contain distinct positive integers.",
                )

            object.__setattr__(
                self,
                "support",
                tuple(sorted(map(int, support))),
            )


@dataclass(frozen=True)
class ChangePoint(Mechanism):
    """
    Prespecified structural changes in the log-baseline intensity.

    Parameters
    ----------
    dates : sequence of str, date or numpy.datetime64
        Nonempty, strictly increasing, timezone-naive changepoint timestamps
        lying strictly inside the training observation span.
    effect : {"level", "slope", "both"}, default="level"
        Whether changepoints change the baseline level, slope or both.
    regularization : float, default=0.
        Nonnegative L2 penalty strength for changepoint coefficients.
    """

    dates: Sequence[str | date | np.datetime64]
    effect: ChangePointEffect = "level"
    regularization: float = 0.

    def __post_init__(self) -> None:
        effects = get_args(ChangePointEffect)

        if self.effect not in effects:
            raise ValueError(
                f"Unknown changepoint effect: {self.effect!r}.\n"
                f"Available effects: {', '.join(map(repr, effects))}."
            )

        _validate_regularization(
            self.regularization,
            "Changepoint regularization"
        )
        object.__setattr__(
            self,
            "dates",
            _ordered_dates(self.dates, "Changepoints"),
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

    if any(
        a >= b
        for a, b in zip(dates, dates[1:])
    ):
        raise ValueError(f"{name} must be strictly increasing.")

    return dates
