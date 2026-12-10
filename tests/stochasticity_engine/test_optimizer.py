from dataclasses import dataclass
from typing import Annotated, NamedTuple

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import BatchArrival, Calendar, LinearTrend, ModelOptimizer
from stochasticity_engine.core.errors import NoValidModelError
from stochasticity_engine.evaluation import optimizer as optimization
from stochasticity_engine.evaluation.acquisition import (
    categorical_kernel,
    next_candidate,
    upper_confidence_bound,
)
from stochasticity_engine.specifications import Mechanism


@pytest.fixture
def records():
    origin = np.datetime64("2026-01-05T00:00", "us")
    occurrences = pl.DataFrame({
        "time": origin + np.array([1, 2, 4, 6]) * np.timedelta64(1, "h"),
        "mark": [1, 2, 2, 3],
    })
    exposure = pl.DataFrame({
        "start": np.array([origin]),
        "end": np.array([origin + np.timedelta64(8, "h")]),
    })

    return occurrences, exposure


def test_explicit_configurations(records):
    optimizer = ModelOptimizer(
        *records, timestamp="time",
        configurations=[{}, {"periodicity": Calendar()}, {}],
    )

    for attribute in ("model", "results"):
        with pytest.raises(RuntimeError, match="run"):
            getattr(optimizer, attribute)

    assert optimizer.run() is optimizer
    table = optimizer.results
    assert table.height == 2
    assert not {"model", "run"} & set(table.columns)
    assert table["bic"].is_sorted()
    assert optimizer.model.evaluate().bic == pytest.approx(table["bic"][0])
    assert table["n_occurrences"].to_list() == [4, 4]
    assert table["out_of_sample_evaluate_seconds"].dtype == pl.Float64
    assert table["out_of_sample_evaluate_seconds"].null_count() == 2

    for name in ("initialization_seconds", "fit_seconds", "evaluate_seconds"):
        assert (table[name] >= 0).all()


@pytest.mark.parametrize("method", ["grid", "random", "bayesian"])
def test_search_space(records, method):
    optimizer = ModelOptimizer(
        *records, timestamp="time", method=method,
        search_space={
            "periodicity": [None, Calendar(.5), Calendar(1.)],
            "trend": [None, LinearTrend()],
        },
        max_trials=4, seed=7,
    ).run()
    table = optimizer.results
    assert table.height == 4
    assert table.select("periodicity", "calendar_regularization", "trend").unique().height == 4
    assert table["bic"].is_sorted()
    assert optimizer.model.evaluate().bic == pytest.approx(table["bic"][0])


def test_predictive_objective(records):
    optimizer = ModelOptimizer(
        *records, timestamp="time", marks="mark",
        mark_support={"mark": range(1, 4)}, mark_smoothing=.5,
        configurations={"Poisson": {}, "Calendar": {"periodicity": Calendar()}},
        test_size=.5, objective="out_of_sample_log_likelihood",
    ).run()
    table = optimizer.results
    assert table["out_of_sample_log_likelihood"].is_sorted(descending=True)
    assert table["out_of_sample_n_occurrences"].to_list() == [2, 2]
    assert (table["out_of_sample_evaluate_seconds"] >= 0).all()
    assert optimizer.model.evaluate().n_occurrences == 2


def test_no_finite_objective(records):
    optimizer = ModelOptimizer(
        *records, timestamp="time", marks="mark", configurations=[{}],
        test_size=.5, objective="out_of_sample_log_likelihood",
    )

    with pytest.raises(NoValidModelError, match="out_of_sample_log_likelihood") as exc:
        optimizer.run()

    assert exc.value.results is optimizer.results
    assert np.isneginf(exc.value.results["out_of_sample_log_likelihood"][0])


@pytest.mark.parametrize("options", [
    {},
    {"configurations": []},
    {"configurations": [{}], "search_space": {}},
    {"search_space": {"trend": []}},
    {"search_space": {"unknown": [None]}},
    {"search_space": {"batch": [None, BatchArrival()]}},
    {"configurations": [{}], "max_trials": 0},
    {"configurations": [{}], "max_trials": True},
    {"configurations": [{}], "objective": "unknown"},
    {"configurations": [{}], "objective": "out_of_sample_log_likelihood"},
    {"configurations": [{}], "method": "unknown"},
    {"configurations": [{}], "test_size": .5, "cutoff": "2026-01-05T04:00"},
])
def test_invalid_options(records, options):
    with pytest.raises(ValueError):
        ModelOptimizer(*records, timestamp="time", **options)


def test_categorical_kernel():
    encoded = np.array([[0, 0], [0, 1], [2, 1]])
    covariance = categorical_kernel(encoded, encoded)
    np.testing.assert_allclose(covariance, [
        [1., .5, .25], [.5, 1., .5], [.25, .5, 1.],
    ])
    assert (np.linalg.eigvalsh(covariance) > 0).all()


def test_acquisition():
    encoded = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    values = np.array([0., 10.])
    acquisition = upper_confidence_bound(encoded[:2], values, encoded[2:])
    assert acquisition[1] > acquisition[0]
    assert next_candidate(
        encoded, [2, 3], [0, 1], values.tolist(),
        np.random.default_rng(7), initial_points=2,
    ) == 3


def test_acquisition_ignores_nonfinite_observations():
    encoded = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    chosen = next_candidate(
        encoded, [2, 3], [0, 1], [-np.inf, 0.],
        np.random.default_rng(7), initial_points=2,
    )
    assert chosen in (2, 3)


def test_discovered_mechanisms(monkeypatch):
    @dataclass(frozen=True)
    class NewMechanism(Mechanism):
        strength: float = 1.

    annotations = {
        **optimization.TemporalPointProcess.__init__.__annotations__,
        "extra": NewMechanism | None,
    }
    monkeypatch.setattr(optimization.TemporalPointProcess.__init__, "__annotations__", annotations)
    mechanisms = optimization._mechanism_types()
    assert mechanisms["periodicity"] is Calendar
    assert mechanisms["extra"] is NewMechanism
    assert "mark_smoothing" not in mechanisms
    candidates, codes = optimization._candidates(None, {"extra": [None, NewMechanism()]})
    assert codes.shape == (2, len(mechanisms))
    rows = [optimization._configuration_row(config) for config in candidates]
    assert rows[0]["extra_strength"] is None
    assert rows[1]["extra"] == "NewMechanism"
    assert rows[1]["extra_strength"] == 1.


def test_discovered_objectives(monkeypatch):
    class ExtendedEvaluation(NamedTuple):
        n_parameters: Annotated[int, "in_sample"]
        exposure_hours: float
        loss: Annotated[float, "minimize"]
        new_score: Annotated[float, "maximize"]
        criterion: Annotated[float | None, "minimize", "in_sample"]

    monkeypatch.setattr(optimization, "Evaluation", ExtendedEvaluation)
    assert optimization._objective_directions() == {
        "loss": -1, "new_score": 1, "criterion": -1,
        "out_of_sample_loss": -1, "out_of_sample_new_score": 1,
    }
    evaluation = ExtendedEvaluation(2, 10., 3., 4., 5.)
    assert optimization._evaluation_row(evaluation, out_of_sample=True) == {
        "out_of_sample_exposure_hours": 10.,
        "out_of_sample_loss": 3., "out_of_sample_new_score": 4.,
    }


def test_existing_objectives():
    directions = optimization._objective_directions()
    assert directions["aic"] == directions["bic"] == -1
    assert directions["log_likelihood"] == directions["out_of_sample_log_likelihood"] == 1
    assert "out_of_sample_bic" not in directions
    assert "exposure_hours" not in directions
    assert "n_parameters" not in directions
