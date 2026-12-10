from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from stochasticity_engine.core.inputs import Inputs


@pytest.fixture
def occurrences() -> pl.DataFrame:
    return pl.DataFrame({
        "recorded_at": [
            "2026-01-01 09:00:00",
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:00",
            "2026-01-01 11:00:00",
            "2026-01-01 11:30:00",
        ],
        "sensor": ["A", "A", "A", "A", "B"],
        "event_type": ["Warning", "Error", "Warning", "Error", "Warning"],
        "severity": [1, 3, 2, 3, 1],
    })


@pytest.fixture
def exposure() -> pl.DataFrame:
    return pl.DataFrame({
        "sensor": ["A", "A", "B", "C"],
        "start": [
            "2026-01-01 09:00:00",
            "2026-01-01 11:00:00",
            "2026-01-01 09:00:00",
            "2026-01-01 09:00:00",
        ],
        "end": [
            "2026-01-01 11:00:00",
            "2026-01-01 13:00:00",
            "2026-01-01 12:00:00",
            "2026-01-01 12:00:00",
        ],
    })


@pytest.fixture
def mapping() -> dict:
    return {
        "timestamp": "recorded_at",
        "dimension": "sensor",
        "marks": ("event_type", "severity"),
    }


@pytest.fixture
def univariate_exposure() -> pl.DataFrame:
    return pl.DataFrame({
        "start": ["2026-01-01 09:00:00"],
        "end": ["2026-01-01 12:00:00"],
    })


@pytest.mark.parametrize("marks, expected", [
    (None, ()),
    ("severity", ("severity",)),
    (["event_type", "severity"], ("event_type", "severity")),
    (("event_type", "severity"), ("event_type", "severity")),
])
def test_mark_mapping(occurrences, exposure, marks, expected):
    inputs = Inputs(
        occurrences, exposure,
        timestamp="recorded_at", dimension="sensor", marks=marks,
    )

    assert inputs.columns_mapping == ("recorded_at", "sensor", expected)
    assert inputs.occurrences.columns == occurrences.columns
    assert inputs.occurrences.schema["recorded_at"].base_type() == pl.Datetime
    assert inputs.occurrences.schema["sensor"] == pl.String

    for column in ("event_type", "severity"):
        if column in expected:
            assert isinstance(inputs.occurrences.schema[column], pl.Enum)
            assert inputs.occurrences[column].cast(pl.String).to_list() == (
                occurrences[column].cast(pl.String).to_list()
            )
        else:
            assert inputs.occurrences.schema[column] == occurrences.schema[column]


def test_explicit_exposure(occurrences, exposure, mapping):
    inputs = Inputs(occurrences, exposure, **mapping)

    assert inputs.occurrences.height == occurrences.height
    assert_frame_equal(
        inputs.exposure.sort("sensor", "start"),
        exposure.with_columns(pl.col("start", "end").str.to_datetime())
        .sort("sensor", "start"),
    )
    assert "C" in inputs.exposure["sensor"].to_list()
    assert inputs.occurrences["recorded_at"].is_duplicated().sum() == 2
    assert occurrences.schema["recorded_at"] == pl.String
    assert exposure.schema["start"] == pl.String


@pytest.mark.parametrize("dimension", [None, "sensor"])
def test_inferred_exposure(occurrences, dimension):
    inputs = Inputs(occurrences, timestamp="recorded_at", dimension=dimension)
    start = datetime(2026, 1, 1, 9)
    end = datetime(2026, 1, 1, 11, 30, 1)

    expected = pl.DataFrame(
        {"start": [start], "end": [end]}
        if dimension is None else
        {dimension: ["A", "B"], "start": [start] * 2, "end": [end] * 2}
    )

    assert_frame_equal(
        inputs.exposure if dimension is None else inputs.exposure.sort(dimension),
        expected,
        check_column_order=False,
    )


def test_univariate_explicit_exposure(occurrences, univariate_exposure):
    inputs = Inputs(
        occurrences.select("recorded_at"),
        univariate_exposure,
        timestamp="recorded_at",
    )

    assert inputs.columns_mapping == ("recorded_at", None, ())
    assert inputs.occurrences.columns == ["recorded_at"]
    assert inputs.exposure.columns == ["start", "end"]


@pytest.mark.parametrize("representation", ["polars", "pandas", "records", "mapping"])
def test_input_formats(occurrences, exposure, mapping, representation):
    if representation == "pandas":
        pytest.importorskip("pyarrow")

    conversions = {
        "polars": lambda df: df,
        "pandas": lambda df: df.to_pandas(),
        "records": lambda df: df.to_dicts(),
        "mapping": lambda df: df.to_dict(as_series=False),
    }
    convert = conversions[representation]
    expected = Inputs(occurrences, exposure, **mapping)
    actual = Inputs(convert(occurrences), convert(exposure), **mapping)

    assert_frame_equal(actual.occurrences, expected.occurrences)
    assert_frame_equal(actual.exposure, expected.exposure)


def test_predefined_mark_enum(occurrences, exposure, mapping):
    dtype = pl.Enum(["Warning", "Error", "Information"])
    occurrences = occurrences.with_columns(pl.col("event_type").cast(dtype))
    inputs = Inputs(occurrences, exposure, **mapping)

    assert inputs.occurrences.schema["event_type"] == dtype


@pytest.mark.parametrize("labels", [
    {"A": 1, "B": 2, "C": 3},
    {"A": 1.5, "B": 2.5, "C": 3.5},
])
def test_numeric_dimensions(occurrences, exposure, mapping, labels):
    occurrences = occurrences.with_columns(pl.col("sensor").replace_strict(labels))
    exposure = exposure.with_columns(pl.col("sensor").replace_strict(labels))
    inputs = Inputs(occurrences, exposure, **mapping)

    assert inputs.occurrences.height == occurrences.height
    assert inputs.exposure.height == exposure.height
    assert inputs.occurrences.schema["sensor"] == occurrences.schema["sensor"]


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_datetime_precision(occurrences, exposure, mapping, unit):
    occurrences = occurrences.with_columns(
        pl.col("recorded_at").str.to_datetime(time_unit=unit)
    )
    exposure = exposure.with_columns(
        pl.col("start", "end").str.to_datetime(time_unit=unit)
    )
    inputs = Inputs(occurrences, exposure, **mapping)

    assert inputs.occurrences.schema["recorded_at"] == pl.Datetime(unit)
    assert inputs.exposure.schema["start"] == pl.Datetime(unit)
    assert inputs.exposure.schema["end"] == pl.Datetime(unit)


def test_fractional_seconds(occurrences, exposure, mapping):
    occurrences = occurrences.with_columns(
        pl.col("recorded_at").str.to_datetime() + pl.duration(microseconds=123456)
    )
    inputs = Inputs(occurrences, exposure, **mapping)

    assert inputs.occurrences["recorded_at"].equals(occurrences["recorded_at"])


def test_incompatible_datetime_precision(occurrences, exposure, mapping):
    occurrences = occurrences.with_columns(
        pl.col("recorded_at").str.to_datetime(time_unit="ns")
    )
    exposure = exposure.with_columns(
        pl.col("start", "end").str.to_datetime(time_unit="us")
    )

    with pytest.raises(pl.exceptions.SchemaError):
        Inputs(occurrences, exposure, **mapping)


@pytest.mark.parametrize("source", ["datetime", "string"])
def test_timezone_warning(univariate_exposure, source):
    timestamp = (
        datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
        if source == "datetime" else "2026-01-01T10:00:00Z"
    )

    with pytest.warns(UserWarning, match="Timezone"):
        inputs = Inputs(
            pl.DataFrame({"recorded_at": [timestamp]}),
            univariate_exposure,
            timestamp="recorded_at",
        )

    assert inputs.occurrences.schema["recorded_at"].time_zone is None
    assert inputs.occurrences["recorded_at"][0] == datetime(2026, 1, 1, 10)


@pytest.mark.parametrize("all_null", [False, True])
def test_end_imputation(occurrences, exposure, mapping, all_null):
    exposure = (
        exposure.filter(pl.col("start") == "2026-01-01 09:00:00")
        .with_columns(pl.lit(None).alias("end"))
        if all_null else
        exposure.with_columns(
            pl.when(pl.col("sensor") == "B").then(None)
            .otherwise(pl.col("end")).alias("end")
        )
    )

    before = datetime.now().replace(microsecond=0)
    inputs = Inputs(occurrences, exposure, **mapping)
    after = datetime.now()

    assert inputs.exposure["end"].null_count() == 0

    imputed = inputs.exposure.filter(
        pl.col("sensor").is_in(["A", "B", "C"] if all_null else ["B"])
    )["end"]
    lower = max(before, datetime(2026, 1, 1, 11, 30, 1))
    upper = max(after, datetime(2026, 1, 1, 11, 30, 1))

    assert all(lower <= end <= upper for end in imputed)

    if not all_null:
        expected = exposure.filter(pl.col("end").is_not_null()).with_columns(
            pl.col("start", "end").str.to_datetime()
        )
        assert_frame_equal(
            inputs.exposure.filter(pl.col("sensor") != "B").sort("sensor", "start"),
            expected.sort("sensor", "start"),
        )


def test_future_end_imputation():
    future = datetime.now().replace(microsecond=0) + timedelta(days=1)
    occurrences = pl.DataFrame({"recorded_at": [future]})
    exposure = pl.DataFrame({"start": [future - timedelta(hours=1)], "end": [None]})
    inputs = Inputs(occurrences, exposure, timestamp="recorded_at")

    assert inputs.exposure["end"][0] == future + timedelta(seconds=1)


@pytest.mark.parametrize("timestamp, valid", [
    ("2026-01-01 08:59:59", False),
    ("2026-01-01 09:00:00", True),
    ("2026-01-01 11:59:59.999999", True),
    ("2026-01-01 12:00:00", False),
    ("2026-01-01 12:00:01", False),
])
def test_exposure_boundaries(univariate_exposure, timestamp, valid):
    occurrences = pl.DataFrame({"recorded_at": [timestamp]})

    if valid:
        assert Inputs(
            occurrences, univariate_exposure, timestamp="recorded_at"
        ).occurrences.height == 1
    else:
        with pytest.raises(ValueError, match="outside exposure"):
            Inputs(occurrences, univariate_exposure, timestamp="recorded_at")


@pytest.mark.parametrize("transform, error, message", [
    (lambda df: df.head(0), ValueError, "empty"),
    (lambda df: df.drop("recorded_at"), ValueError, "missing required columns"),
    (lambda df: df.drop("sensor"), ValueError, "missing required columns"),
    (lambda df: df.drop("severity"), ValueError, "missing required columns"),
    (lambda df: df.with_columns(pl.lit(None).alias("recorded_at")), ValueError, "Null values"),
    (lambda df: df.with_columns(pl.lit(None).alias("sensor")), ValueError, "Null values"),
    (lambda df: df.with_columns(pl.lit(None).alias("severity")), ValueError, "Null values"),
    (lambda df: df.with_columns(pl.lit("invalid").alias("recorded_at")), ValueError, "timestamp"),
    (lambda df: df.with_columns(pl.lit("2026-02-30 10:00:00").alias("recorded_at")), ValueError, "datetime"),
    (lambda df: df.with_columns(pl.lit("2026-01-01").alias("recorded_at")), ValueError, "timestamp"),
    (lambda df: df.with_columns(pl.lit(date(2026, 1, 1)).alias("recorded_at")), TypeError, "datetime"),
    (lambda df: df.with_columns(pl.lit(123).alias("recorded_at")), TypeError, "datetime"),
    (lambda df: df.with_columns(pl.lit("D").alias("sensor")), ValueError, "outside exposure"),
    (lambda df: df.with_columns(pl.lit("2026-01-01 15:00:00").alias("recorded_at")), ValueError, "outside exposure"),
], ids=[
    "empty", "missing_timestamp", "missing_dimension", "missing_mark",
    "null_timestamp", "null_dimension", "null_mark", "invalid_string",
    "invalid_date", "date_string", "date_dtype", "integer_timestamp",
    "unknown_dimension", "outside_exposure",
])
def test_invalid_occurrences(occurrences, exposure, mapping, transform, error, message):
    with pytest.raises(error, match=message):
        Inputs(transform(occurrences), exposure, **mapping)


@pytest.mark.parametrize("transform, message", [
    (lambda df: df.head(0), "empty"),
    (lambda df: df.drop("sensor"), "missing required columns"),
    (lambda df: df.drop("start"), "missing required columns"),
    (lambda df: df.drop("end"), "missing required columns"),
    (lambda df: df.with_columns(pl.lit(None).alias("start")), "Null values"),
    (lambda df: df.with_columns(pl.lit(None).alias("sensor")), "Null values"),
    (lambda df: df.with_columns(pl.col("start").alias("end")), "precede"),
    (lambda df: df.with_columns(pl.lit("2025-01-01 00:00:00").alias("end")), "precede"),
    (lambda df: pl.concat([df, df.head(1)]), "Overlapping exposure"),
    (lambda df: pl.concat([df, pl.DataFrame({
        "sensor": ["A"], "start": ["2026-01-01 10:00:00"],
        "end": ["2026-01-01 12:00:00"],
    })]), "Overlapping exposure"),
    (lambda df: df.filter(pl.col("sensor") != "B"), "outside exposure"),
    (lambda df: df.with_columns(
        pl.when((pl.col("sensor") == "A") & (pl.col("start") == "2026-01-01 11:00:00"))
        .then(pl.lit("2026-01-01 11:15:00")).otherwise(pl.col("start")).alias("start")
    ), "outside exposure"),
], ids=[
    "empty", "missing_dimension", "missing_start", "missing_end",
    "null_start", "null_dimension", "zero_duration", "negative_duration",
    "duplicate_intervals", "overlapping_intervals", "missing_dimension_exposure", "gap",
])
def test_invalid_exposure(occurrences, exposure, mapping, transform, message):
    with pytest.raises(ValueError, match=message):
        Inputs(occurrences, transform(exposure), **mapping)


@pytest.mark.parametrize("overrides", [
    {"marks": "recorded_at"},
    {"marks": "sensor"},
    {"marks": ["severity", "severity"]},
    {"dimension": "recorded_at"},
])
def test_duplicate_column_mapping(occurrences, exposure, mapping, overrides):
    with pytest.raises(ValueError, match="distinct"):
        Inputs(occurrences, exposure, **(mapping | overrides))


@pytest.mark.parametrize("dimension", ["start", "end"])
@pytest.mark.parametrize("explicit", [False, True])
def test_reserved_dimension_name(occurrences, exposure, dimension, explicit):
    occurrences = occurrences.rename({"sensor": dimension})

    with pytest.raises(ValueError, match="[Dd]imension.*(boundary|start|end)"):
        Inputs(
            occurrences, exposure if explicit else None,
            timestamp="recorded_at", dimension=dimension,
        )


@pytest.mark.parametrize("n", [1, 2])
def test_single_timestamp_inference(occurrences, exposure, mapping, n):
    occurrences = occurrences.filter(
        pl.col("recorded_at") == "2026-01-01 10:00:00"
    ).head(n)

    with pytest.raises(ValueError, match="single timestamp"):
        Inputs(occurrences, **mapping)

    assert Inputs(occurrences, exposure, **mapping).occurrences.height == n
