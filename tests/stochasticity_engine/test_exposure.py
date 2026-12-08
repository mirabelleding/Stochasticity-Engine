from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from stochasticity_engine.core.exposure import prepare_exposure
from stochasticity_engine.core.inputs import Inputs
from stochasticity_engine.inference.log_likelihood import temporal_log_likelihood
from stochasticity_engine.mechanisms.baseline import fit_baseline


@pytest.fixture
def occurrences():
    return pl.DataFrame({
        "recorded_at": [
            "2026-01-01 09:00:00", "2026-01-01 10:00:00",
            "2026-01-01 10:00:00", "2026-01-01 11:00:00",
            "2026-01-01 11:30:00",
        ],
        "sensor": ["A", "A", "A", "A", "B"],
    })


@pytest.fixture
def exposure():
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


def test_prepared_multivariate_exposure(occurrences, exposure):
    inputs = Inputs(occurrences, exposure, timestamp="recorded_at", dimension="sensor")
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


def test_prepared_univariate_exposure(occurrences):
    inputs = Inputs(
        occurrences.select("recorded_at"),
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
def test_numeric_dimension_labels(occurrences, exposure, string_events):
    mapping = {"A": 10, "B": 20, "C": 30}
    events = occurrences.with_columns(pl.col("sensor").replace_strict(mapping))
    if string_events:
        events = events.with_columns(pl.col("sensor").cast(pl.String))

    inputs = Inputs(
        events, exposure.with_columns(pl.col("sensor").replace_strict(mapping)),
        timestamp="recorded_at", dimension="sensor",
    )
    (
        dimensions, event_dimensions, interval_dimensions,
        interval_hours, event_counts, exposure_hours,
    ) = prepare_exposure(inputs)

    assert dimensions == (10, 20, 30)
    np.testing.assert_array_equal(event_counts, [4, 1, 0])


def test_inferred_exposure(occurrences):
    inputs = Inputs(occurrences, timestamp="recorded_at", dimension="sensor")
    (
        dimensions, event_dimensions, interval_dimensions,
        interval_hours, event_counts, exposure_hours,
    ) = prepare_exposure(inputs)

    assert dimensions == ("A", "B")
    np.testing.assert_allclose(exposure_hours, [2.5 + 1 / 3600] * 2)


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_exposure_duration_precision(occurrences, exposure, unit):
    inputs = Inputs(
        occurrences.with_columns(pl.col("recorded_at").str.to_datetime(time_unit=unit)),
        exposure.with_columns(pl.col("start", "end").str.to_datetime(time_unit=unit)),
        timestamp="recorded_at", dimension="sensor",
    )
    (
        dimensions, event_dimensions, interval_dimensions,
        interval_hours, event_counts, exposure_hours,
    ) = prepare_exposure(inputs)
    np.testing.assert_allclose(exposure_hours, [4., 3., 3.])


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


def test_poisson_pipeline(occurrences, exposure):
    inputs = Inputs(occurrences, exposure, timestamp="recorded_at", dimension="sensor")
    _, _, _, _, event_counts, exposure_hours = prepare_exposure(inputs)
    rates = fit_baseline(event_counts, exposure_hours)
    likelihood = temporal_log_likelihood(
        rates, rates * exposure_hours, counts=event_counts,
    )

    np.testing.assert_allclose(rates, [1., 1 / 3, 0.])
    assert likelihood == pytest.approx(-5. - np.log(3.))
