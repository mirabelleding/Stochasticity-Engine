from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import (
    BatchArrival,
    Evaluation,
    ExponentialKernel,
    MarkovChain,
    ModelOptimizer,
    TemporalPointProcess,
    chronological_split,
)
from stochasticity_engine.core import inputs
from stochasticity_engine.inference.fit import MarkData, fit_process
from stochasticity_engine.inference.latent import LatentFit

EVALUATION_ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def evaluation_times(hours):
    return EVALUATION_ORIGIN + np.rint(np.asarray(hours) * 60).astype(
        "timedelta64[m]",
    )


def test_public_evaluation_and_split():
    occurrences = pl.DataFrame({
        "occurred_at": (
            evaluation_times([1, 2, 4, 5])
            .astype("datetime64[us]")
        ),
        "mark": ["a", "a", "b", "a"],
    })
    exposure = pl.DataFrame({
        "start": evaluation_times([0]).astype("datetime64[us]"),
        "end": evaluation_times([8]).astype("datetime64[us]"),
    })
    split = chronological_split(
        occurrences,
        exposure,
        evaluation_times(4),
        timestamp="occurred_at",
        marks="mark",
    )
    assert split.train_occurrences.height == 2
    assert split.test_occurrences.height == 2
    assert (
        split.train_exposure["end"].to_numpy()[0]
        == evaluation_times(4)
    )
    assert (
        split.test_exposure["start"].to_numpy()[0]
        == evaluation_times(4)
    )
    assert split.train_occurrences.schema["mark"] == pl.String
    model = TemporalPointProcess(
        split.train_occurrences, split.train_exposure,
        timestamp="occurred_at",
        marks="mark",
    ).fit()
    score = model.evaluate(split.test_occurrences, split.test_exposure)
    assert np.isfinite(score.temporal_log_likelihood)
    assert np.isneginf(score.log_likelihood)
    metrics = model.evaluate()
    assert isinstance(metrics, Evaluation)
    assert isinstance(score, Evaluation)
    assert metrics.n_parameters == score.n_parameters
    assert metrics.n_occurrences == 2
    assert metrics.exposure_hours == score.exposure_hours == 4.
    assert score.aic is None
    assert score.bic is None
    assert metrics.aic is not None
    assert metrics.bic is not None
    assert not hasattr(model, "score")
    assert (
        model.summary().sections["Model Statistics"]["exposure_hours"]
        == 4.
    )

    for arguments in (
        (split.test_occurrences, None),
        (None, split.test_exposure),
    ):
        with pytest.raises(ValueError, match="Supply both"):
            model.evaluate(*arguments)
    empty = model.evaluate(
        split.test_occurrences.head(0),
        split.test_exposure,
    )
    assert empty.log_likelihood == pytest.approx(-2.)
    optimizer = ModelOptimizer(
        occurrences, exposure,
        timestamp="occurred_at",
        marks="mark",
        configurations=[{}],
        cutoff=evaluation_times(4),
        trial_timeout=None,
    ).run()
    scored = optimizer.results
    assert "out_of_sample_log_likelihood" not in scored.columns
    assert scored["exposure_hours"][0] == 4.
    assert scored["out_of_sample_evaluate_seconds"][0] is None
    assert not {
        "out_of_sample_n_parameters",
        "out_of_sample_aic",
        "out_of_sample_bic",
    } & set(scored.columns)


@pytest.mark.parametrize("events", [[], [5, 6]])
def test_evaluate_open_exposure(monkeypatch, events):



    class Clock(datetime):
        @classmethod
        def now(cls):
            return evaluation_times(8).astype("datetime64[us]").item()

    monkeypatch.setattr(inputs, "datetime", Clock)
    model = TemporalPointProcess(
        pl.DataFrame(
            {"time": evaluation_times([1, 2]).astype("datetime64[us]")},
        ),
        pl.DataFrame({
            "start": evaluation_times([0]).astype("datetime64[us]"),
            "end": evaluation_times([4]).astype("datetime64[us]"),
        }),
        timestamp="time",
    ).fit()
    occurrences = pl.DataFrame(
        {"time": evaluation_times(events).astype("datetime64[us]")},
    )
    exposure = pl.DataFrame({
        "start": evaluation_times([4]).astype("datetime64[us]"),
        "end": [None],
    })
    score = model.evaluate(occurrences, exposure)
    assert score.exposure_hours == 4.
    assert score.log_likelihood == pytest.approx(
        len(events) * np.log(.5) - 2,
    )


OPTIONS_ORIGIN = np.datetime64("2026-01-05T00:00", "us")


def options_times(hours):
    return OPTIONS_ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


def options_data():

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


def test_explicit_support_and_smoothing():
    occurrences, exposure = options_data()
    split = chronological_split(
        occurrences, exposure,
        timestamp="time",
        marks="mark",
        test_size=.3,
    )
    model = TemporalPointProcess(
        split.train_occurrences, split.train_exposure,
        timestamp="time",
        marks="mark",
        mark_support={"mark": range(1, 4)},
        mark_smoothing=.5,
    ).fit()
    mark = model.result.marks["mark"]
    assert mark.categories == ("1", "2", "3")
    np.testing.assert_allclose(
        mark.probabilities[0],
        [2.5 / 5.5, 2.5 / 5.5, .5 / 5.5],
    )
    score = model.evaluate(split.test_occurrences, split.test_exposure)
    assert score.mark_log_likelihood == pytest.approx(
        2 * np.log(.5 / 5.5),
    )


@pytest.mark.parametrize(
    "support",
    [
        {"unknown": [1]},
        {"mark": [1]},
        {"mark": [1, 1, 2]},
        {"mark": []},
    ],
)
def test_invalid_support(support):
    occurrences, exposure = options_data()

    with pytest.raises(ValueError):
        TemporalPointProcess(
            occurrences,
            exposure,
            timestamp="time",
            marks="mark",
            mark_support=support,
        )


FORECAST_ORIGIN = np.datetime64("2026-01-05T00:00:00", "ns")
END = FORECAST_ORIGIN + np.timedelta64(4, "h")


def test_public_api():

    model = TemporalPointProcess(
        {
            "time": [
                "2026-01-04 22:00", "2026-01-04 22:00",
                "2026-01-04 23:00",
            ],
            "subject": ["a", "a", "a"],
            "mark": ["x", "y", "x"],
        },
        {
            "subject": ["a"],
            "start": ["2026-01-04 21:00"],
            "end": ["2026-01-05 00:00"],
        },
        timestamp="time",
        dimension="subject",
        marks="mark",
        batch=BatchArrival(),
    ).fit()
    forecast = model.predict(
        FORECAST_ORIGIN, END,
        n_simulations=20,
        seed=1,
    )
    assert forecast.pmf.sum() == pytest.approx(1.)
    simulation = model.simulate(FORECAST_ORIGIN, END, seed=1)
    assert isinstance(simulation, pl.DataFrame)
    assert simulation.columns == ["time", "subject", "mark"]
    assert (
        simulation.schema["mark"]
        == model.inputs.occurrences.schema["mark"]
    )


PROCESS_ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def timestamps(hours):
    return PROCESS_ORIGIN + np.rint(np.asarray(hours) * 60).astype(
        "timedelta64[m]",
    )


@pytest.fixture
def process_data():
    times = timestamps([5, 1, 1, 3, 1, 5, 6, 5, 2, 2])
    dims = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1])
    marks = {
        "severity": MarkData(
            ("low", "high", "unused"),
            np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1]),
        ),
    }

    return (
        times, dims,
        timestamps([0, 0, 0]), timestamps([8, 8, 8]),
        np.arange(3), ("A", "B", "C"), marks,
    )


@pytest.mark.intensive
def test_latent_hawkes_batch_dispatch():
    times = timestamps(
        [1., 1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2],
    )
    dims = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    starts, ends = timestamps([0, 0]), timestamps([20, 20])
    result = fit_process(
        times, dims, starts, ends, np.arange(2), ("A", "B"), {},
        excitation=ExponentialKernel(True),
        latent=MarkovChain(),
        batch=BatchArrival(),
    )
    assert result.n_arrivals == 10
    assert result.n_occurrences == 11
    assert isinstance(result.temporal, LatentFit)
    assert result.temporal.alpha.shape == (2, 2)
    assert result.log_likelihood == pytest.approx(
        result.temporal.log_likelihood + result.batch.log_likelihood
    )
    assert result.mark_log_likelihood == pytest.approx(0.)


def test_model_with_polars():
    occurrences = pl.DataFrame({
        "time": [
            "2026-01-05 01:00", "2026-01-05 01:00",
            "2026-01-05 03:00",
        ],
        "sensor": ["A", "A", "B"],
        "severity": pl.Series(
            ["high", "low", "high"],
            dtype=pl.Enum(["low", "high", "unused"]),
        ),
    })
    exposure = pl.DataFrame({
        "sensor": ["B", "C", "A"],
        "start": ["2026-01-05 00:00"] * 3,
        "end": ["2026-01-05 04:00"] * 3,
    })
    model = TemporalPointProcess(
        occurrences, exposure,
        timestamp="time",
        dimension="sensor",
        marks="severity",
        batch=BatchArrival(),
    )

    with pytest.raises(RuntimeError, match="fit"):
        _ = model.result

    assert model.fit() is model
    assert model.result.dimensions == ("A", "B", "C")
    assert model.result.n_occurrences == 3
    assert model.result.n_arrivals == 2
    np.testing.assert_allclose(
        model.result.temporal.rates,
        [.25, .25, 0.],
    )
    np.testing.assert_allclose(
        model.result.marks["severity"].probabilities,
        [[.5, .5, 0.], [0., 1., 0.], [0., 0., 0.]],
    )


def test_invalid_public_configuration():
    process_data = {"time": ["2026-01-05 01:00", "2026-01-05 02:00"]}

    with pytest.raises(TypeError, match="trend"):
        TemporalPointProcess(
            process_data,
            timestamp="time",
            trend=True,
        )

    with pytest.raises(ValueError, match="observed marks"):
        TemporalPointProcess(
            process_data,
            timestamp="time",
            latent=MarkovChain(modulates=("marks",)),
        )


def test_model_inferred_exposure():
    model = TemporalPointProcess(
        {"time": ["2026-01-05 01:00", "2026-01-05 03:00"]},
        timestamp="time",
    ).fit()
    assert model.result.dimensions == (None,)
    assert model.result.n_arrivals == 2
    assert (
        model.result.observation_end
        == np.datetime64("2026-01-05T03:00:01")
    )
    np.testing.assert_allclose(
        model.result.temporal.rates, [2 / (2 + 1 / 3600)],
    )
