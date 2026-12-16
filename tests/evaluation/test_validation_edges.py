from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import (
    TemporalPointProcess,
    chronological_split,
)

ORIGIN = np.datetime64("2026-01-05", "us")


def times(hours):
    return ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


@pytest.fixture
def records():
    occurrences = pl.DataFrame({
        "time": times([1, 2, 5, 6]),
    })
    exposure = pl.DataFrame({
        "start": times([0]),
        "end": times([8]),
    })

    return occurrences, exposure


@pytest.mark.parametrize("cutoff, message", [
    ("invalid", "timezone-naive timestamp"),
    ("NaT", "Cutoff cannot be missing"),
    (np.datetime64(1, "ps"), "precision must not exceed nanoseconds"),
    (times(0), "inside the observation span"),
    (times(8), "inside the observation span"),
    (ORIGIN + np.timedelta64(30, "m"), "training occurrences"),
])
def test_invalid_cutoff(records, cutoff, message):
    with pytest.raises(ValueError, match=message):
        chronological_split(*records, cutoff, timestamp="time")


def test_split_requires_partition_specification(records):
    with pytest.raises(ValueError, match="exactly one"):
        chronological_split(*records, timestamp="time")


@pytest.fixture
def dimension_model():
    occurrences = pl.DataFrame({
        "time": times([1, 2, 3]),
        "subject": ["A", "A", "B"],
    })
    exposure = pl.DataFrame({
        "subject": ["A", "B"],
        "start": times([0, 0]),
        "end": times([4, 4]),
    })

    return TemporalPointProcess(
        occurrences, exposure,
        timestamp="time",
        dimension="subject",
    ).fit()


def test_out_of_sample_dimension_mapping(dimension_model):
    occurrences = pl.DataFrame({
        "time": times([5, 6, 7]),
        "subject": ["B", "A", "B"],
    })
    exposure = pl.DataFrame({
        "subject": ["B", "A"],
        "start": times([4, 4]),
        "end": times([8, 8]),
    })
    score = dimension_model.evaluate(occurrences, exposure)
    expected = (
        np.log(.5) + 2 * np.log(.25)
        - 4 * (.5 + .25)
    )

    assert score.n_occurrences == 3
    assert score.exposure_hours == 8.
    assert score.temporal_log_likelihood == pytest.approx(expected)


@pytest.mark.parametrize("with_occurrences", (False, True))
def test_reject_unseen_dimension(dimension_model, with_occurrences):
    occurrences = pl.DataFrame({
        "time": times([5]),
        "subject": ["C"],
    })

    if not with_occurrences:
        occurrences = occurrences.head(0)

    exposure = pl.DataFrame({
        "subject": ["C"],
        "start": times([4]),
        "end": times([8]),
    })

    with pytest.raises(
        ValueError, match="Unknown out-of-sample dimension: 'C'",
    ):
        dimension_model.evaluate(occurrences, exposure)
