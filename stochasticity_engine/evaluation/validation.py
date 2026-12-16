from __future__ import annotations

from math import ceil, isfinite
from numbers import Real
from typing import NamedTuple
from warnings import catch_warnings, simplefilter

import numpy as np
import polars as pl

from stochasticity_engine.core._types import (
    EvaluationData,
    MarkColumns,
    RecordsInput,
    Timestamp,
)
from stochasticity_engine.core.inputs import (
    ColumnsMapping,
    Inputs,
    to_polars,
    validate_exposure,
)
from stochasticity_engine.evaluation.likelihood import History
from stochasticity_engine.inference.fit import ProcessFit
from stochasticity_engine.utilities.timestamps import to_datetime64


class ChronologicalSplit(NamedTuple):
    """
    Chronologically partitioned occurrence and exposure records.

    Attributes
    ----------
    train_occurrences, test_occurrences : polars.DataFrame
        Occurrences strictly before and at or after the cutoff, respectively.
    train_exposure, test_exposure : polars.DataFrame
        Observation intervals clipped to their corresponding partitions.
    """

    train_occurrences: pl.DataFrame
    train_exposure: pl.DataFrame
    test_occurrences: pl.DataFrame
    test_exposure: pl.DataFrame


def prepare_history(
    occurrences: pl.DataFrame,
    exposure: pl.DataFrame,
    mapping: ColumnsMapping,
    fitted: ProcessFit,
) -> History:
    def encode_dimensions(data: pl.DataFrame) -> np.ndarray:
        if mapping.dimension is None:
            return np.zeros(data.height, dtype=np.int64)

        indices = {
            label: i for i, label in enumerate(fitted.dimensions)
        }

        try:
            return np.array(
                [
                    indices[label]
                    for label in data[mapping.dimension].to_list()
                ],
                dtype=np.int64,
            )

        except KeyError as exc:
            raise ValueError(
                f"Unknown out-of-sample dimension: {exc.args[0]!r}.",
            ) from exc

    marks = {}

    for name, mark in fitted.marks.items():
        categories = {
            value: i for i, value in enumerate(mark.categories)
        }
        marks[name] = np.array(
            [
                categories.get(value, -1)
                for value in occurrences[name].cast(pl.String).to_list()
            ],
            dtype=np.int64,
        )

    return History(
        occurrences[mapping.timestamp].to_numpy(),
        encode_dimensions(occurrences),
        exposure["start"].to_numpy(),
        exposure["end"].to_numpy(),
        encode_dimensions(exposure),
        marks,
    )


def validate_out_of_sample(
    occurrences: RecordsInput,
    exposure: RecordsInput,
    mapping: ColumnsMapping,
    training_occurrences: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    occurrences = to_polars(occurrences)

    if occurrences.is_empty():
        # Empty test periods still contain survival information.
        exposure = validate_exposure(
            to_polars(exposure),
            dimension=mapping.dimension,
        )

        return training_occurrences.head(0), exposure

    inputs = Inputs(
        occurrences, exposure,
        timestamp=mapping.timestamp,
        dimension=mapping.dimension,
        marks=mapping.marks,
    )

    return inputs.occurrences, inputs.exposure


def prepare_out_of_sample(
    occurrences: RecordsInput,
    exposure: RecordsInput,
    mapping: ColumnsMapping,
    fitted: ProcessFit,
    training_occurrences: pl.DataFrame,
) -> History:
    occurrences, exposure = validate_out_of_sample(
        occurrences, exposure, mapping, training_occurrences,
    )

    return prepare_history(occurrences, exposure, mapping, fitted)


def occurrence_cutoff(
    timestamps: np.ndarray,
    test_size: float,
) -> np.datetime64:
    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, Real)
        or not isfinite(test_size)
        or not 0 < test_size < 1
    ):
        raise ValueError(
            "test_size must be a fraction strictly between zero and one.",
        )

    unique, counts = np.unique(timestamps, return_counts=True)

    if len(unique) < 2:
        raise ValueError(
            "An occurrence-count split requires distinct timestamps.",
        )

    target = len(timestamps) - ceil(len(timestamps) * test_size)
    boundaries = np.cumsum(counts)[:-1]
    index = np.argmin(np.abs(boundaries - target))

    return unique[index + 1]


def chronological_split(
    occurrences: RecordsInput,
    exposure: RecordsInput | None,
    cutoff: Timestamp | None = None,
    *,
    test_size: float | None = None,
    timestamp: str,
    dimension: str | None = None,
    marks: MarkColumns | None = None,
) -> ChronologicalSplit:
    """
    Partition occurrence records and exposure chronologically.

    Parameters
    ----------
    occurrences : RecordsInput
        Observed occurrence records.
    exposure : RecordsInput or None
        Observation intervals; None infers exposure from occurrences.
    cutoff : Timestamp or None, default=None
        Explicit timezone-naive partition boundary strictly inside the
        observation span.
    test_size : float or None, default=None
        Approximate held-out occurrence fraction strictly between zero and
        one. The nearest feasible boundary preserves timestamp ties.
    timestamp : str
        Occurrence timestamp column.
    dimension : str or None, default=None
        Dimension column, if applicable.
    marks : str, sequence of str or None, default=None
        Categorical mark column names.

    Returns
    -------
    ChronologicalSplit
        Four Polars DataFrames containing training and held-out occurrences
        and their corresponding clipped exposure intervals.

    Raises
    ------
    ValueError
        If the partition specification is invalid, the cutoff falls outside
        the observation span, or training occurrences or test exposure
        are absent.

    Notes
    -----
    Supply exactly one of cutoff and test_size. Occurrences at the cutoff
    belong to the test partition. Empty test occurrence periods are valid
    and retain their exposure information for survival likelihoods.
    """

    if (cutoff is None) == (test_size is None):
        raise ValueError("Supply exactly one of cutoff or test_size.")

    inputs = Inputs(
        occurrences, exposure,
        timestamp=timestamp,
        dimension=dimension,
        marks=marks,
    )

    if test_size is not None:
        cutoff = occurrence_cutoff(
            inputs.occurrences[timestamp].to_numpy(), test_size,
        )

    else:
        try:
            with catch_warnings():
                simplefilter("error", UserWarning)
                cutoff = to_datetime64(cutoff)

        except (TypeError, ValueError, UserWarning) as exc:
            raise ValueError(
                "Cutoff must be a timezone-naive timestamp.",
            ) from exc

        if np.isnat(cutoff):
            raise ValueError("Cutoff cannot be missing.")

    occurrences = inputs.occurrences.with_columns(
        pl.col(name).cast(pl.String)
        for name in inputs.columns_mapping.marks
    )
    exposure = inputs.exposure
    starts, ends = exposure["start"].to_numpy(), exposure["end"].to_numpy()
    times = occurrences[timestamp].to_numpy()

    # Preserve the input datetime precision, promoting only if necessary.
    unit = np.result_type(
        starts.dtype, ends.dtype, times.dtype, cutoff.dtype,
        np.dtype("datetime64[ms]"),
    )

    if np.datetime_data(unit)[0] not in ("ms", "us", "ns"):
        raise ValueError("Cutoff precision must not exceed nanoseconds.")

    cutoff = cutoff.astype(unit)

    if not starts.min() < cutoff < ends.max():
        raise ValueError("Cutoff must lie inside the observation span.")

    occurrences = occurrences.with_columns(
        pl.Series(timestamp, times.astype(unit, copy=False)),
    )
    exposure = exposure.with_columns(
        pl.Series("start", starts.astype(unit, copy=False)),
        pl.Series("end", ends.astype(unit, copy=False)),
    )
    before = times < cutoff

    train_occurrences = occurrences.filter(pl.Series(before))
    test_occurrences = occurrences.filter(pl.Series(~before))

    left, right = starts < cutoff, ends > cutoff

    train_exposure = (
        exposure
        .filter(pl.Series(left))
        .with_columns(
            pl.Series(
                "end", np.minimum(ends[left], cutoff)
                .astype(unit)
            ),
        )
    )
    test_exposure = (
        exposure
        .filter(pl.Series(right))
        .with_columns(
            pl.Series(
                "start", np.maximum(starts[right], cutoff)
                .astype(unit)
            ),
        )
    )

    if train_occurrences.is_empty() or test_exposure.is_empty():
        raise ValueError(
            "Split requires training occurrences and out-of-sample exposure.",
        )

    return ChronologicalSplit(
        train_occurrences, train_exposure,
        test_occurrences, test_exposure,
    )


def prepare_evaluation_data(
    occurrences: RecordsInput,
    exposure: RecordsInput | None,
    *,
    timestamp: str,
    dimension: str | None = None,
    marks: MarkColumns | None = None,
    cutoff: Timestamp | None = None,
    test_size: float | None = None,
) -> EvaluationData:
    if cutoff is not None or test_size is not None:
        return chronological_split(
            occurrences, exposure, cutoff,
            timestamp=timestamp,
            dimension=dimension,
            marks=marks,
            test_size=test_size,
        )

    inputs = Inputs(
        occurrences, exposure,
        timestamp=timestamp,
        dimension=dimension,
        marks=marks,
    )

    return inputs.occurrences, inputs.exposure, None, None
