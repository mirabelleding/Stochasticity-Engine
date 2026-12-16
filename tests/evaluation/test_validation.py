from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import chronological_split
from stochasticity_engine.evaluation.likelihood import History, evaluate_history
from stochasticity_engine.evaluation.validation import occurrence_cutoff
from stochasticity_engine.inference.fit import MarkData, fit_process

EVALUATION_ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def evaluation_times(hours):
    return EVALUATION_ORIGIN + np.rint(np.asarray(hours) * 60).astype(
        "timedelta64[m]",
    )


def history(events, start, end, marks=None):
    return History(
        evaluation_times(events), np.zeros(len(events), dtype=int),
        evaluation_times([start]), evaluation_times([end]), np.array([0]),
        {} if marks is None else {"mark": np.array(marks, dtype=int)},
    )


def fit(training, **options):
    return fit_process(
        *training[:5], (None,),
        {name: MarkData(
            ("a", "b"),
            codes,
        ) for name, codes in training.marks.items()},
        **options,
    )


def test_reject_overlapping_out_of_sample():
    training = history([1, 2], 0, 4)
    with pytest.raises(ValueError, match="observation_end"):
        evaluate_history(fit(training), training, history([5], 3, 6))


OPTIONS_ORIGIN = np.datetime64("2026-01-05T00:00", "us")


def options_times(hours):
    return OPTIONS_ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


def data():

    return (
        pl.DataFrame({
            "time": options_times([1, 2, 3, 3, 100, 101]),
            "mark": [1, 1, 2, 2, 3, 3],
        }),
        pl.DataFrame({
            "start": options_times([0]),
            "end": options_times([110]),
        }),
    )


@pytest.mark.parametrize(
    ("hours", "size", "cut"),
    [
        ([0, 1, 2, 100, 101], .4, 100),
        ([101, 100, 2, 0, 1], .4, 100),
        ([1, 2, 3, 3, 3, 10], .5, 3),
        ([1, 1, 1, 10], .99, 10),
        ([1, 2, 2, 3], .5, 2),
    ],
)
def test_occurrence_cutoff(hours, size, cut):
    assert occurrence_cutoff(options_times(hours), size) == options_times(cut)


@pytest.mark.parametrize(
    "size",
    [0., 1., -.2, 1.1, np.nan, np.inf, True, "0.2"],
)
def test_invalid_test_size(size):
    with pytest.raises(ValueError, match="test_size"):
        occurrence_cutoff(options_times([1, 2]), size)


def test_single_timestamp_cannot_split():
    with pytest.raises(ValueError, match="distinct timestamps"):
        occurrence_cutoff(options_times([1, 1]), .5)


def test_split_by_count():
    occurrences, exposure = data()
    split = chronological_split(
        occurrences, exposure,
        timestamp="time",
        marks="mark",
        test_size=.3,
    )
    assert split.train_occurrences.height == 4
    assert split.test_occurrences.height == 2
    assert split.train_exposure["end"].to_numpy()[0] == options_times(100)
    assert split.test_exposure["start"].to_numpy()[0] == options_times(100)

    with pytest.raises(ValueError, match="exactly one"):
        chronological_split(
            occurrences,
            exposure,
            cutoff=options_times(100),
            test_size=.3,
            timestamp="time",
        )
