from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Any, Literal, Protocol, TypeAlias, TypedDict

import numpy as np
import pandas as pd
import polars as pl

RecordsInput: TypeAlias = (
    pd.DataFrame
    | pl.DataFrame
    | Mapping[str, Sequence[Any]]
    | Sequence[Mapping[str, Any]]
)

Timestamp: TypeAlias = str | date | np.datetime64
MarkColumns: TypeAlias = str | Sequence[str]
MarkSupport: TypeAlias = Mapping[str, Sequence[str | int]]

CalendarComponent: TypeAlias = Literal[
    "weekday", "hour", "weekhour", "month",
]

MarkovKind: TypeAlias = Literal["ctmc"]
MarkovModulation: TypeAlias = Literal["baseline", "marks"]
BatchDistribution: TypeAlias = Literal[
    "empirical", "geometric", "shifted_poisson",
]

ChangePointEffect: TypeAlias = Literal["level", "slope", "both"]
SearchMethod: TypeAlias = Literal["grid", "random", "bayesian"]


class Mechanism:
    """Base type for stochastic mechanism specifications."""


Configuration: TypeAlias = Mapping[str, Mechanism | None]
CandidateConfiguration: TypeAlias = dict[str, Mechanism | None]
Configurations: TypeAlias = (
    Mapping[str, Configuration]
    | Sequence[Configuration]
)

SearchSpace: TypeAlias = Mapping[str, Sequence[Mechanism | None]]
EvaluationData: TypeAlias = tuple[
    pl.DataFrame, pl.DataFrame,
    pl.DataFrame | None, pl.DataFrame | None,
]

TrialDiagnostics: TypeAlias = dict[str, str | int | float | bool | None]
TrialRow: TypeAlias = dict[str, Any]
DimensionLabels: TypeAlias = tuple[Any, ...]
SummarySection: TypeAlias = dict[str, Any]
ExposureData: TypeAlias = tuple[
    DimensionLabels, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]

ExcitationTimeline: TypeAlias = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float,
]

Objective: TypeAlias = Callable[[np.ndarray], tuple[float, np.ndarray]]
ProfileObjective: TypeAlias = Callable[
    [np.ndarray], tuple[float, np.ndarray, np.ndarray],
]

LatentParameters: TypeAlias = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    tuple[np.ndarray, ...], np.ndarray | None, float | None,
]

LatentGradients: TypeAlias = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    tuple[np.ndarray, ...], np.ndarray | None, float | None,
]


class ModelOptions(TypedDict):
    timestamp: str
    dimension: str | None
    marks: MarkColumns | None
    mark_support: MarkSupport | None
    mark_smoothing: float


class BaselineIntegral(Protocol):
    def __call__(
        self,
        params: np.ndarray,
        log_rates: np.ndarray | None = None,
        *,
        gradient: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


class LatentEvaluator(Protocol):
    def __call__(
        self,
        rates: np.ndarray,
        params: np.ndarray,
        q: np.ndarray,
        multipliers: np.ndarray,
        log_marks: Sequence[np.ndarray] = (),
        alpha: np.ndarray | None = None,
        beta: float | None = None,
        *,
        return_states: bool = False,
        gradient: bool = False,
    ) -> tuple[float, np.ndarray | LatentGradients]: ...
