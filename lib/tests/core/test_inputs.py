from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from stochasticity_engine.core.inputs import Inputs, prepare_exposure


@pytest.fixture
def exposure_occurrences():
    return pl.DataFrame({
        "recorded_at": [
            "2026-01-01 09:00:00", "2026-01-01 10:00:00",
            "2026-01-01 10:00:00", "2026-01-01 11:00:00",
            "2026-01-01 11:30:00",
        ],
        "sensor": ["A", "A", "A", "A", "B"],
    })


@pytest.fixture
def exposure_exposure():
    return pl.DataFrame({
        "sensor": ["C", "A", "B", "A"],
        "start": [
            "2026-01-01 09:00:00", "2026-01-01 11:00:00",
            "2026-01-01 09:00:00", "2026-01-01 09:00:00",
        ],
        "end": [
            "2026-01-01 12:00:00", "2026-01-01 13:00:00",
            "2026-01-01 12:00:00", "2026-01-01 11:00:00",
        ],
    })


def test_prepared_multivariate_exposure(
    exposure_occurrences,
    exposure_exposure,
):
    inputs = Inputs(
        exposure_occurrences, exposure_exposure,
        timestamp="recorded_at",
        dimension="sensor",
    )
    (
        dimensions, event_dimensions, interval_dimensions,
        interval_hours, event_counts, exposure_hours,
    ) = prepare_exposure(inputs)

    assert dimensions == ("A", "B", "C")
    np.testing.assert_array_equal(event_dimensions, [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(interval_dimensions, [2, 0, 1, 0])
    np.testing.assert_array_equal(event_counts, [4, 1, 0])
    np.testing.assert_allclose(interval_hours, [3., 2., 3., 2.])
    np.testing.assert_allclose(exposure_hours, [4., 3., 3.])
    assert inputs.occurrences.schema["sensor"] == pl.String
    assert inputs.exposure.schema["sensor"] == pl.String


def test_prepared_univariate_exposure(exposure_occurrences):
    inputs = Inputs(
        exposure_occurrences.select("recorded_at"),
        pl.DataFrame({
            "start": ["2026-01-01 09:00:00"],
            "end": ["2026-01-01 12:00:00"],
        }),
        timestamp="recorded_at",
    )
    (
        dimensions, event_dimensions, interval_dimensions,
        interval_hours, event_counts, exposure_hours,
    ) = prepare_exposure(inputs)

    assert dimensions == (None,)
    np.testing.assert_array_equal(event_dimensions, np.zeros(5, dtype=int))
    np.testing.assert_array_equal(interval_dimensions, [0])
    np.testing.assert_array_equal(event_counts, [5])
    np.testing.assert_allclose(exposure_hours, [3.])


@pytest.mark.parametrize("string_events", [False, True])
def test_numeric_dimension_labels(
    exposure_occurrences,
    exposure_exposure,
    string_events,
):
    mapping = {"A": 10, "B": 20, "C": 30}
    events = exposure_occurrences.with_columns(
        pl.col("sensor").replace_strict(mapping),
    )

    if string_events:
        events = events.with_columns(pl.col("sensor").cast(pl.String))

    inputs = Inputs(
        events,
        exposure_exposure.with_columns(
            pl.col("sensor").replace_strict(mapping),
        ),
        timestamp="recorded_at",
        dimension="sensor",
    )
    (
        dimensions, event_dimensions, interval_dimensions,
        interval_hours, event_counts, exposure_hours,
    ) = prepare_exposure(inputs)

    assert dimensions == (10, 20, 30)
    np.testing.assert_array_equal(event_counts, [4, 1, 0])


def test_fractional_exposure_duration():
    inputs = Inputs(
        pl.DataFrame({"t": ["2026-01-01 09:00:00"]}),
        pl.DataFrame({
            "start": ["2026-01-01 09:00:00"],
            "end": ["2026-01-01 09:00:00.250000"],
        }),
        timestamp="t",
    )
    _, _, _, _, _, exposure_hours = prepare_exposure(inputs)
    np.testing.assert_allclose(exposure_hours, [0.25 / 3600], atol=0)


@pytest.fixture
def inputs_occurrences() -> pl.DataFrame:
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
def inputs_exposure() -> pl.DataFrame:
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
def test_mark_mapping(inputs_occurrences, inputs_exposure, marks, expected):
    inputs = Inputs(
        inputs_occurrences, inputs_exposure,
        timestamp="recorded_at",
        dimension="sensor",
        marks=marks,
    )

    assert inputs.columns_mapping == ("recorded_at", "sensor", expected)
    assert inputs.occurrences.columns == inputs_occurrences.columns
    assert inputs.occurrences.schema["recorded_at"].base_type() == pl.Datetime
    assert inputs.occurrences.schema["sensor"] == pl.String

    for column in ("event_type", "severity"):
        if column in expected:
            assert isinstance(inputs.occurrences.schema[column], pl.Enum)
            assert inputs.occurrences[column].cast(pl.String).to_list() == (
                inputs_occurrences[column].cast(pl.String).to_list()
            )

        else:
            assert (
                inputs.occurrences.schema[column]
                == inputs_occurrences.schema[column]
            )


def test_explicit_exposure(inputs_occurrences, inputs_exposure, mapping):
    inputs = Inputs(inputs_occurrences, inputs_exposure, **mapping)

    assert inputs.occurrences.height == inputs_occurrences.height
    assert_frame_equal(
        inputs.exposure.sort("sensor", "start"),
        inputs_exposure.with_columns(pl.col("start", "end").str.to_datetime())
        .sort("sensor", "start"),
    )
    assert "C" in inputs.exposure["sensor"].to_list()
    assert inputs.occurrences["recorded_at"].is_duplicated().sum() == 2
    assert inputs_occurrences.schema["recorded_at"] == pl.String
    assert inputs_exposure.schema["start"] == pl.String


@pytest.mark.parametrize("dimension", [None, "sensor"])
def test_inferred_exposure(inputs_occurrences, dimension):
    inputs = Inputs(
        inputs_occurrences,
        timestamp="recorded_at",
        dimension=dimension,
    )
    start = datetime(2026, 1, 1, 9)
    end = datetime(2026, 1, 1, 11, 30, 1)

    expected = pl.DataFrame(
        {"start": [start], "end": [end]}
        if dimension is None else
        {dimension: ["A", "B"], "start": [start] * 2, "end": [end] * 2}
    )

    assert_frame_equal(
        inputs.exposure
        if dimension is None
        else inputs.exposure.sort(
            dimension,
        ),
        expected,
        check_column_order=False,
    )

    _, _, _, _, _, exposure_hours = prepare_exposure(inputs)
    np.testing.assert_allclose(
        exposure_hours,
        [2.5 + 1 / 3600] * (1 if dimension is None else 2),
    )


def test_univariate_explicit_exposure(inputs_occurrences, univariate_exposure):
    inputs = Inputs(
        inputs_occurrences.select("recorded_at"),
        univariate_exposure,
        timestamp="recorded_at",
    )

    assert inputs.columns_mapping == ("recorded_at", None, ())
    assert inputs.occurrences.columns == ["recorded_at"]
    assert inputs.exposure.columns == ["start", "end"]


@pytest.mark.parametrize("representation", [
    "pandas",
    "records",
    "mapping",
])
def test_input_formats(
    inputs_occurrences,
    inputs_exposure,
    mapping,
    representation,
):

    conversions = {
        "pandas": lambda df: df.to_pandas(),
        "records": lambda df: df.to_dicts(),
        "mapping": lambda df: df.to_dict(as_series=False),
    }
    convert = conversions[representation]
    expected = Inputs(inputs_occurrences, inputs_exposure, **mapping)
    actual = Inputs(
        convert(inputs_occurrences),
        convert(inputs_exposure),
        **mapping,
    )

    assert_frame_equal(actual.occurrences, expected.occurrences)
    assert_frame_equal(actual.exposure, expected.exposure)


def test_predefined_mark_enum(inputs_occurrences, inputs_exposure, mapping):
    dtype = pl.Enum(["Warning", "Error", "Information"])
    inputs_occurrences = inputs_occurrences.with_columns(
        pl.col("event_type").cast(dtype),
    )
    inputs = Inputs(inputs_occurrences, inputs_exposure, **mapping)

    assert inputs.occurrences.schema["event_type"] == dtype


@pytest.mark.parametrize("labels", [
    {"A": 1, "B": 2, "C": 3},
    {"A": 1.5, "B": 2.5, "C": 3.5},
])
def test_numeric_dimensions(
    inputs_occurrences,
    inputs_exposure,
    mapping,
    labels,
):
    inputs_occurrences = inputs_occurrences.with_columns(
        pl.col("sensor").replace_strict(labels),
    )
    inputs_exposure = inputs_exposure.with_columns(
        pl.col("sensor").replace_strict(labels),
    )
    inputs = Inputs(inputs_occurrences, inputs_exposure, **mapping)

    assert inputs.occurrences.height == inputs_occurrences.height
    assert inputs.exposure.height == inputs_exposure.height
    assert (
        inputs.occurrences.schema["sensor"]
        == inputs_occurrences.schema["sensor"]
    )


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_datetime_precision(inputs_occurrences, inputs_exposure, mapping, unit):
    inputs_occurrences = inputs_occurrences.with_columns(
        pl.col("recorded_at").str.to_datetime(time_unit=unit)
    )
    inputs_exposure = inputs_exposure.with_columns(
        pl.col("start", "end").str.to_datetime(time_unit=unit)
    )
    inputs = Inputs(inputs_occurrences, inputs_exposure, **mapping)

    assert inputs.occurrences.schema["recorded_at"] == pl.Datetime(unit)
    assert inputs.exposure.schema["start"] == pl.Datetime(unit)
    assert inputs.exposure.schema["end"] == pl.Datetime(unit)

    _, _, _, _, _, exposure_hours = prepare_exposure(inputs)
    np.testing.assert_allclose(exposure_hours, [4., 3., 3.])


def test_fractional_seconds(inputs_occurrences, inputs_exposure, mapping):
    inputs_occurrences = inputs_occurrences.with_columns(
        pl.col("recorded_at").str.to_datetime() + pl.duration(
            microseconds=123456,
        )
    )
    inputs = Inputs(inputs_occurrences, inputs_exposure, **mapping)

    assert inputs.occurrences["recorded_at"].equals(
        inputs_occurrences["recorded_at"],
    )


def test_incompatible_datetime_precision(
    inputs_occurrences,
    inputs_exposure,
    mapping,
):
    inputs_occurrences = inputs_occurrences.with_columns(
        pl.col("recorded_at").str.to_datetime(time_unit="ns")
    )
    inputs_exposure = inputs_exposure.with_columns(
        pl.col("start", "end").str.to_datetime(time_unit="us")
    )

    with pytest.raises(pl.exceptions.SchemaError):
        Inputs(inputs_occurrences, inputs_exposure, **mapping)


@pytest.mark.parametrize("source", ["datetime", "string"])
def test_timezone_warning(univariate_exposure, source):
    timestamp = (
        datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
        if source == "datetime"
        else "2026-01-01T10:00:00Z"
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
def test_end_imputation(inputs_occurrences, inputs_exposure, mapping, all_null):
    inputs_exposure = (
        inputs_exposure.filter(pl.col("start") == "2026-01-01 09:00:00")
        .with_columns(pl.lit(None).alias("end"))
        if all_null else
        inputs_exposure.with_columns(
            pl.when(pl.col("sensor") == "B").then(None)
            .otherwise(pl.col("end")).alias("end")
        )
    )

    before = datetime.now().replace(microsecond=0)
    inputs = Inputs(inputs_occurrences, inputs_exposure, **mapping)
    after = datetime.now()

    assert inputs.exposure["end"].null_count() == 0

    imputed = inputs.exposure.filter(
        pl.col("sensor").is_in(["A", "B", "C"] if all_null else ["B"])
    )["end"]
    lower = max(before, datetime(2026, 1, 1, 11, 30, 1))
    upper = max(after, datetime(2026, 1, 1, 11, 30, 1))

    assert all(lower <= end <= upper for end in imputed)

    if not all_null:
        expected = inputs_exposure.filter(
            pl.col("end").is_not_null(),
        ).with_columns(
            pl.col("start", "end").str.to_datetime()
        )
        assert_frame_equal(
            inputs.exposure.filter(pl.col("sensor") != "B").sort(
                "sensor", "start",
            ),
            expected.sort("sensor", "start"),
        )


def test_future_end_imputation():
    future = datetime.now().replace(microsecond=0) + timedelta(days=1)
    inputs_occurrences = pl.DataFrame({"recorded_at": [future]})
    inputs_exposure = pl.DataFrame({
        "start": [future - timedelta(hours=1)],
        "end": [None],
    })
    inputs = Inputs(
        inputs_occurrences, inputs_exposure,
        timestamp="recorded_at",
    )

    assert inputs.exposure["end"][0] == future + timedelta(seconds=1)


@pytest.mark.parametrize("timestamp, valid", [
    ("2026-01-01 08:59:59", False),
    ("2026-01-01 09:00:00", True),
    ("2026-01-01 11:59:59.999999", True),
    ("2026-01-01 12:00:00", False),
    ("2026-01-01 12:00:01", False),
])
def test_exposure_boundaries(univariate_exposure, timestamp, valid):
    inputs_occurrences = pl.DataFrame({"recorded_at": [timestamp]})

    if valid:
        assert Inputs(
            inputs_occurrences, univariate_exposure,
            timestamp="recorded_at"
        ).occurrences.height == 1

    else:
        with pytest.raises(ValueError, match="outside exposure"):
            Inputs(
                inputs_occurrences, univariate_exposure,
                timestamp="recorded_at",
            )


@pytest.mark.parametrize("transform, error, message", [
    (lambda df: df.head(0), ValueError, "empty"),
    (lambda df: df.drop("recorded_at"), ValueError, "missing required columns"),
    (lambda df: df.drop("sensor"), ValueError, "missing required columns"),
    (lambda df: df.drop("severity"), ValueError, "missing required columns"),
    (lambda df: df.with_columns(
        pl.lit(None).alias("recorded_at"),
    ), ValueError, "Null values"),
    (lambda df: df.with_columns(
        pl.lit(None).alias("sensor"),
    ), ValueError, "Null values"),
    (lambda df: df.with_columns(
        pl.lit(None).alias("severity"),
    ), ValueError, "Null values"),
    (lambda df: df.with_columns(
        pl.lit("invalid").alias("recorded_at"),
    ), ValueError, "timestamp"),
    (lambda df: df.with_columns(
        pl.lit("2026-02-30 10:00:00").alias("recorded_at"),
    ), ValueError, "datetime"),
    (lambda df: df.with_columns(
        pl.lit("2026-01-01").alias("recorded_at"),
    ), ValueError, "timestamp"),
    (lambda df: df.with_columns(
        pl.lit(date(2026, 1, 1)).alias("recorded_at"),
    ), TypeError, "datetime"),
    (lambda df: df.with_columns(
        pl.lit(123).alias("recorded_at"),
    ), TypeError, "datetime"),
    (lambda df: df.with_columns(
        pl.lit("D").alias("sensor"),
    ), ValueError, "outside exposure"),
    (lambda df: df.with_columns(
        pl.lit("2026-01-01 15:00:00").alias("recorded_at"),
    ), ValueError, "outside exposure"),
], ids=[
    "empty", "missing_timestamp", "missing_dimension", "missing_mark",
    "null_timestamp", "null_dimension", "null_mark", "invalid_string",
    "invalid_date", "date_string", "date_dtype", "integer_timestamp",
    "unknown_dimension", "outside_exposure",
])
def test_invalid_occurrences(
    inputs_occurrences,
    inputs_exposure,
    mapping,
    transform,
    error,
    message,
):
    with pytest.raises(error, match=message):
        Inputs(transform(inputs_occurrences), inputs_exposure, **mapping)


@pytest.mark.parametrize("transform, message", [
    (lambda df: df.head(0), "empty"),
    (lambda df: df.drop("sensor"), "missing required columns"),
    (lambda df: df.drop("start"), "missing required columns"),
    (lambda df: df.drop("end"), "missing required columns"),
    (lambda df: df.with_columns(pl.lit(None).alias("start")), "Null values"),
    (lambda df: df.with_columns(pl.lit(None).alias("sensor")), "Null values"),
    (lambda df: df.with_columns(pl.col("start").alias("end")), "precede"),
    (lambda df: df.with_columns(
        pl.lit("2025-01-01 00:00:00").alias("end"),
    ), "precede"),
    (lambda df: pl.concat([df, df.head(1)]), "Overlapping exposure"),
    (lambda df: pl.concat([df, pl.DataFrame({
        "sensor": ["A"], "start": ["2026-01-01 10:00:00"],
        "end": ["2026-01-01 12:00:00"],
    })]), "Overlapping exposure"),
    (lambda df: df.filter(pl.col("sensor") != "B"), "outside exposure"),
    (lambda df: df.with_columns(
        pl.when(
            (pl.col("sensor") == "A") & (pl.col("start") == "2026-01-01 11:00:00"),
        )
        .then(pl.lit(
            "2026-01-01 11:15:00",
        )).otherwise(pl.col("start")).alias("start")
    ), "outside exposure"),
], ids=[
    "empty", "missing_dimension", "missing_start", "missing_end",
    "null_start", "null_dimension", "zero_duration", "negative_duration",
    "duplicate_intervals", "overlapping_intervals", "missing_dimension_exposure", "gap",
])
def test_invalid_exposure(
    inputs_occurrences,
    inputs_exposure,
    mapping,
    transform,
    message,
):
    with pytest.raises(ValueError, match=message):
        Inputs(inputs_occurrences, transform(inputs_exposure), **mapping)


@pytest.mark.parametrize("overrides", [
    {"marks": "recorded_at"},
    {"marks": "sensor"},
    {"marks": ["severity", "severity"]},
    {"dimension": "recorded_at"},
])
def test_duplicate_column_mapping(
    inputs_occurrences,
    inputs_exposure,
    mapping,
    overrides,
):
    with pytest.raises(ValueError, match="distinct"):
        Inputs(inputs_occurrences, inputs_exposure, **(mapping | overrides))


@pytest.mark.parametrize("dimension", ["start", "end"])
@pytest.mark.parametrize("explicit", [False, True])
def test_reserved_dimension_name(
    inputs_occurrences,
    inputs_exposure,
    dimension,
    explicit,
):
    inputs_occurrences = inputs_occurrences.rename({"sensor": dimension})

    with pytest.raises(ValueError, match="[Dd]imension.*(boundary|start|end)"):
        Inputs(
            inputs_occurrences, inputs_exposure if explicit else None,
            timestamp="recorded_at",
            dimension=dimension,
        )


@pytest.mark.parametrize("n", [1, 2])
def test_single_timestamp_inference(
    inputs_occurrences,
    inputs_exposure,
    mapping,
    n,
):
    inputs_occurrences = inputs_occurrences.filter(
        pl.col("recorded_at") == "2026-01-01 10:00:00"
    ).head(n)

    with pytest.raises(ValueError, match="single timestamp"):
        Inputs(inputs_occurrences, **mapping)

    assert Inputs(
        inputs_occurrences, inputs_exposure,
        **mapping,
    ).occurrences.height == n
