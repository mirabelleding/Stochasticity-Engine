from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import NamedTuple
from warnings import warn

import numpy as np
import pandas as pd
import polars as pl

from stochasticity_engine.core._types import (
    ExposureData,
    MarkColumns,
    RecordsInput,
)


class ColumnsMapping(NamedTuple):
    timestamp: str
    dimension: str | None
    marks: tuple[str, ...]


class Inputs:
    def __init__(
        self,
        occurrences: RecordsInput,
        exposure: RecordsInput | None = None,
        *,
        timestamp: str,
        dimension: str | None = None,
        marks: MarkColumns | None = None,
    ) -> None:
        marks = (marks,) if isinstance(marks, str) else tuple(marks or ())

        self.columns_mapping = ColumnsMapping(
            timestamp=timestamp,
            dimension=dimension,
            marks=marks,
        )

        occurrences = validate_occurrences(
            to_polars(occurrences),
            self.columns_mapping,
        )

        if exposure is not None:
            exposure = validate_exposure(
                to_polars(exposure),
                dimension=dimension,
                latest_occurrence=occurrences[timestamp].max(),
            )

            validate_occurrence_exposure(
                occurrences,
                exposure,
                timestamp=timestamp,
                dimension=dimension,
            )

        else:
            exposure = _infer_exposure(
                occurrences,
                timestamp=timestamp,
                dimension=dimension,
            )

        self.occurrences = occurrences
        self.exposure = exposure


EXPOSURE_INTERVAL_COLS = ["start", "end"]


def to_polars(data: RecordsInput) -> pl.DataFrame:
    if isinstance(data, pl.DataFrame):
        return data.clone()

    if isinstance(data, pd.DataFrame):
        return pl.from_pandas(data)

    return pl.DataFrame(data, infer_schema_length=None)


def _validate_dataframe(
    data: pl.DataFrame,
    required: tuple[str, ...],
    *,
    nullable: tuple[str, ...] = (),
) -> None:
    if data.is_empty():
        raise ValueError("Input DataFrame cannot be empty.")

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"Input schema missing required columns: {sorted(missing)}."
        )

    null_columns = [
        column for column in required
        if column not in nullable and data[column].null_count()
    ]

    if null_columns:
        raise ValueError(f"Null values in: {null_columns}")


def _to_datetime(data: pl.DataFrame, column: str) -> pl.DataFrame:
    dtype = data.schema[column]

    if dtype == pl.String:
        if not data[column].str.contains(r"[ T]\d{2}:\d{2}").all():
            raise ValueError(f"{column!r} must contain valid timestamps")

        try:
            data = data.with_columns(
                data[column].str.to_datetime(strict=True)
            )

        except pl.exceptions.PolarsError as exc:
            raise ValueError(f"Invalid datetime values in {column!r}") from exc

        dtype = data.schema[column]

    if dtype.base_type() != pl.Datetime:
        raise TypeError(f"{column!r} must contain datetime values")

    if dtype.time_zone is not None:
        warn(
            f"Timezone information in {column!r} is discarded.",
            UserWarning,
            stacklevel=2,
        )
        data = data.with_columns(
            pl.col(column).dt.replace_time_zone(None)
        )

    return data


def _impute_end_timestamp(
    data: pl.DataFrame,
    latest_occurrence: datetime | None = None,
) -> pl.DataFrame:
    now = datetime.now()

    end = (
        now
        if latest_occurrence is None
        else max(now, latest_occurrence + timedelta(seconds=1))
    )

    if data["end"].null_count() == data.height:
        return data.with_columns(
            pl.lit(end, dtype=data.schema["start"]).alias("end")
        )

    return data.with_columns(
        pl.col("end").fill_null(
            pl.lit(end, dtype=data.schema["end"])
        )
    )


def validate_occurrences(
    data: pl.DataFrame,
    columns_mapping: ColumnsMapping,
) -> pl.DataFrame:
    timestamp, dimension, marks = columns_mapping

    required_cols = (
        (timestamp, dimension, *marks)
        if dimension is not None
        else (timestamp, *marks)
    )

    if len(required_cols) != len(set(required_cols)):
        raise ValueError(
            "Timestamp, dimension and mark column names must be distinct."
        )

    if columns_mapping.dimension in EXPOSURE_INTERVAL_COLS:
        raise ValueError(
            "Dimension column name conflicts with exposure boundary "
            f"columns {EXPOSURE_INTERVAL_COLS}."
        )

    _validate_dataframe(data, required_cols)

    return (
        data
        .pipe(_to_datetime, columns_mapping.timestamp)
        .pipe(encode_marks, columns_mapping.marks)
    )


def validate_exposure(
    data: pl.DataFrame,
    dimension: str | None = None,
    latest_occurrence: datetime | None = None,
) -> pl.DataFrame:
    required_cols = (
        (dimension, *EXPOSURE_INTERVAL_COLS)
        if dimension is not None
        else EXPOSURE_INTERVAL_COLS
    )

    _validate_dataframe(data, required_cols, nullable=("end",))

    data = _to_datetime(data, "start")

    if data["end"].null_count() != data.height:
        data = _to_datetime(data, "end")

    data = _impute_end_timestamp(data, latest_occurrence)

    if (data["start"] >= data["end"]).any():
        raise ValueError("Exposure interval start must precede end.")

    previous_end = pl.col("end").shift()

    if dimension is not None:
        previous_end = previous_end.over(dimension)

    overlaps = (
        data.sort(*required_cols)
        .filter(pl.col("start") < previous_end)
    )

    if not overlaps.is_empty():
        raise ValueError("Overlapping exposure intervals.")

    return data


def validate_occurrence_exposure(
    occurrences: pl.DataFrame,
    exposure: pl.DataFrame,
    *,
    timestamp: str,
    dimension: str | None,
) -> None:
    dimension_expr = (
        (pl.col(dimension).cast(pl.String).alias("_dimension"),)
        if dimension is not None
        else ()
    )

    # Match each occurrence to its latest exposure start and enforce
    # half-open interval membership.
    invalid = (
        occurrences
        .select(pl.col(timestamp).alias("_timestamp"), *dimension_expr)
        .sort("_timestamp")
        .join_asof(
            exposure
            .select("start", "end", *dimension_expr)
            .sort("start"),
            left_on="_timestamp",
            right_on="start",
            by="_dimension" if dimension is not None else None,
            strategy="backward",
            check_sortedness=False,
        )
        .filter(
            pl.col("end").is_null()
            | (pl.col("_timestamp") >= pl.col("end"))
        )
    )

    if not invalid.is_empty():
        raise ValueError("Occurrences outside exposure intervals.")


def encode_marks(
    data: pl.DataFrame,
    marks: Sequence[str],
) -> pl.DataFrame:
    return data.with_columns(
        pl.col(mark)
        .cast(pl.String)
        .cast(
            pl.Enum(
                data[mark]
                .cast(pl.String)
                .unique()
                .sort()
                .to_list()
            )
        )
        for mark in marks
        if not isinstance(data.schema[mark], pl.Enum)
    )


def _filter_exposure(
    occurrences: pl.DataFrame,
    exposure: pl.DataFrame,
) -> pl.DataFrame:
    subjects = occurrences.select("subject").unique()

    excluded = (
        exposure.select("subject")
        .unique()
        .join(subjects,
        on="subject",
        how="anti")
    )

    if not excluded.is_empty():
        print(
            "Subjects without occurrences excluded from modelling: ",
            ", ".join(sorted(excluded["subject"].to_list())),
        )

    return exposure.join(subjects, on="subject", how="semi")


def _infer_exposure(
    occurrences: pl.DataFrame,
    *,
    timestamp: str,
    dimension: str | None,
) -> pl.DataFrame:
    start = occurrences[timestamp].min()
    end = occurrences[timestamp].max()

    if start == end:
        raise ValueError(
            "Cannot infer exposure from a single timestamp."
        )

    # Extend the inferred exclusive endpoint to include the final occurrence.
    end += timedelta(seconds=1)

    if dimension is None:
        return pl.DataFrame({
            "start": [start],
            "end": [end],
        })

    return (
        occurrences.select(dimension)
        .unique()
        .with_columns(
            start=pl.lit(start),
            end=pl.lit(end),
        )
    )


def prepare_exposure(inputs: Inputs) -> ExposureData:
    occurrences, exposure = inputs.occurrences, inputs.exposure
    dimension = inputs.columns_mapping.dimension

    if dimension is None:
        dimensions = (None,)
        event_dimensions = np.zeros(occurrences.height, dtype=np.int64)
        interval_dimensions = np.zeros(exposure.height, dtype=np.int64)

    else:
        # Use exposure-derived dimension codes to retain dimensions with zero occurrences.
        labels = exposure[dimension].unique().sort()
        dimensions = tuple(labels.to_list())
        dtype = pl.Enum(labels.cast(pl.String).to_list())

        event_dimensions = (
            occurrences[dimension]
            .cast(pl.String)
            .cast(dtype)
            .to_physical()
            .cast(pl.Int64)
            .to_numpy()
        )

        interval_dimensions = (
            exposure[dimension]
            .cast(pl.String)
            .cast(dtype)
            .to_physical()
            .cast(pl.Int64)
            .to_numpy()
        )

    # Subtract timestamps before floating-point conversion to preserve interval precision.
    interval_hours = (
        (exposure["end"].to_numpy() - exposure["start"].to_numpy())
        / np.timedelta64(1, "h")
    )

    event_counts = np.bincount(
        event_dimensions,
        minlength=len(dimensions)
    )

    exposure_hours = np.bincount(
        interval_dimensions,
        weights=interval_hours,
        minlength=len(dimensions),
    )

    return (
        dimensions,
        event_dimensions,
        interval_dimensions,
        interval_hours,
        event_counts,
        exposure_hours,
    )
