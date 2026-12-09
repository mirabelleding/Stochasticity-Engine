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

    def __post_init__(self) -> None:
        if not isfinite(self.regularization) or self.regularization < 0:
            raise ValueError("Calendar regularization must be finite and nonnegative.")


@dataclass(frozen=True)
class LinearTrend(Mechanism):
    pass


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
            raise ValueError("modulates must contain distinct baseline or marks entries.")

        if (
            not isfinite(self.mark_regularization)
            or self.mark_regularization < 0
        ):
            raise ValueError("Mark regularization must be finite and nonnegative.")

        if not isinstance(self.maxiter, Integral) or self.maxiter < 1:
            raise ValueError("maxiter must be a positive integer.")

        object.__setattr__(self, "modulates", modulates)


@dataclass(frozen=True)
class BatchArrival(Mechanism):
    distribution: Literal["empirical"] = "empirical"

    def __post_init__(self) -> None:
        if self.distribution != "empirical":
            raise ValueError("Only empirical batch-size distributions are supported.")


@dataclass(frozen=True)
class ChangePoint(Mechanism):
    dates: Sequence[str | date | np.datetime64]

    def __post_init__(self) -> None:
        if isinstance(self.dates, str) or not len(self.dates):
            raise ValueError("Provide a nonempty sequence of changepoint timestamps.")

        try:
            with catch_warnings():
                simplefilter("error", UserWarning)
                dates = tuple(to_datetime64(t) for t in self.dates)

        except (TypeError, ValueError, UserWarning) as exc:
            raise ValueError("Changepoints must be timezone-naive timestamps.") from exc

        if any(np.isnat(t) for t in dates):
            raise ValueError("Changepoints cannot contain missing timestamps.")

        if any(a >= b for a, b in zip(dates, dates[1:])):
            raise ValueError("Changepoints must be strictly increasing.")

        object.__setattr__(self, "dates", dates)
