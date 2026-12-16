from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, NamedTuple

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import (
    BatchArrival,
    Calendar,
    CappedLinearTrend,
    LinearTrend,
    ModelOptimizer,
    PiecewiseLinearTrend,
)
from stochasticity_engine.core import inputs
from stochasticity_engine.core.errors import NoValidModelError
from stochasticity_engine.core.specifications import Mechanism
from stochasticity_engine.evaluation import optimizer as optimization
from stochasticity_engine.evaluation._trial import TrialTimeout
from stochasticity_engine.evaluation.optimizer import _objective_directions


@pytest.mark.parametrize("options, label, choices", (
    (
        {"method": "invalid"},
        "Available methods:",
        "'grid', 'random', 'bayesian'",
    ),
    ({"objective": "invalid"}, "Available objectives:", ", ".join(
        map(repr, _objective_directions()),
    )),
))
def test_optimizer_option_errors(options, label, choices):
    with pytest.raises(ValueError) as exc:
        ModelOptimizer(
            pl.DataFrame(),
            timestamp="time",
            configurations=[{}],
            **options,
        )

    assert "invalid" in str(exc.value)
    assert str(exc.value).splitlines()[1] == f"{label} {choices}."


EVALUATION_ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def evaluation_times(hours):
    return EVALUATION_ORIGIN + np.rint(np.asarray(hours) * 60).astype(
        "timedelta64[m]",
    )


@pytest.mark.parametrize("cutoff", [None, 4])
def test_optimize_configurations_with_open_exposure(monkeypatch, cutoff):



    class Clock(datetime):
        @classmethod
        def now(cls):
            return evaluation_times(8).astype("datetime64[us]").item()

    monkeypatch.setattr(inputs, "datetime", Clock)
    occurrences = pl.DataFrame({
        "time": evaluation_times([1, 2, 5, 6]).astype("datetime64[us]"),
    })
    exposure = pl.DataFrame({
        "start": evaluation_times([0]).astype("datetime64[us]"),
        "end": [None],
    })
    table = ModelOptimizer(
        occurrences=occurrences,
        exposure=exposure,
        timestamp="time",
        configurations={
            "Poisson": {},
            "Calendar Poisson": {"periodicity": Calendar()},
        },
        cutoff=None if cutoff is None else evaluation_times(cutoff),
        objective="bic" if cutoff is None else "out_of_sample_log_likelihood",
        trial_timeout=None,
    ).run().results

    assert table.height == 2

    poisson = table.filter(pl.col("periodicity").is_null()).row(0, named=True)
    expected = 2 * np.log(.5) - 2

    if cutoff is None:
        assert poisson["log_likelihood"] == pytest.approx(2 * expected)
        assert "out_of_sample_log_likelihood" not in table.columns

    else:
        assert poisson["log_likelihood"] == pytest.approx(expected)
        assert (
            poisson["out_of_sample_log_likelihood"]
            == pytest.approx(expected)
        )
        assert poisson["out_of_sample_exposure_hours"] == 4.
        assert poisson["out_of_sample_n_arrivals"] == 2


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
    "metric",
    ["aic", "bic", "out_of_sample_temporal_log_likelihood"],
)
def test_optimizer_sorting(metric, mocked_trials):
    occurrences, exposure = data()
    table = ModelOptimizer(
        occurrences=occurrences,
        exposure=exposure,
        timestamp="time",
        marks="mark",
        mark_support={"mark": range(1, 4)},
        mark_smoothing=.5,
        configurations={"Poisson": {}, "Calendar": {"periodicity": Calendar()}},
        test_size=.3,
        objective=metric,
        trial_timeout=None,
    ).run().results

    assert table[metric].is_sorted(descending=metric.endswith("log_likelihood"))

    if metric.startswith("out_of_sample_"):
        assert np.isfinite(
            table["out_of_sample_log_likelihood"].to_numpy(),
        ).all()
        assert table["out_of_sample_n_occurrences"].to_list() == [2, 2]

    else:
        assert "out_of_sample_log_likelihood" not in table.columns
        assert (
            table["out_of_sample_evaluate_seconds"].null_count()
            == table.height
        )
        assert table["n_occurrences"].to_list() == [4, 4]


@pytest.fixture
def optimizer_records():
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


def test_explicit_configurations(optimizer_records, mocked_trials):
    optimizer = ModelOptimizer(
        *optimizer_records,
        timestamp="time",
        configurations=[{}, {"periodicity": Calendar()}, {}],
        trial_timeout=None,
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
def test_search_space(optimizer_records, method, mocked_trials):
    optimizer = ModelOptimizer(
        *optimizer_records,
        timestamp="time",
        method=method,
        search_space={
            "periodicity": [None, Calendar(.5), Calendar(1.)],
            "trend": [None, LinearTrend()],
        },
        max_trials=4,
        seed=7,
        trial_timeout=None,
    ).run()
    table = optimizer.results

    assert table.height == 4
    assert table.select(
        "periodicity", "calendar_regularization", "trend",
    ).unique().height == 4
    assert table["bic"].is_sorted()
    assert optimizer.model.evaluate().bic == pytest.approx(table["bic"][0])


def test_predictive_objective(optimizer_records):
    optimizer = ModelOptimizer(
        *optimizer_records,
        timestamp="time",
        marks="mark",
        mark_support={"mark": range(1, 4)},
        mark_smoothing=.5,
        configurations={"Poisson": {}, "Calendar": {"periodicity": Calendar()}},
        test_size=.5,
        objective="out_of_sample_log_likelihood",
        trial_timeout=None,
    ).run()
    table = optimizer.results

    assert table["out_of_sample_log_likelihood"].is_sorted(descending=True)
    assert table["out_of_sample_n_occurrences"].to_list() == [2, 2]
    assert (table["out_of_sample_evaluate_seconds"] >= 0).all()
    assert optimizer.model.evaluate().n_occurrences == 2


def test_no_finite_objective(optimizer_records):
    optimizer = ModelOptimizer(
        *optimizer_records,
        timestamp="time",
        marks="mark",
        configurations=[{}],
        test_size=.5,
        objective="out_of_sample_log_likelihood",
        trial_timeout=None,
    )

    with pytest.raises(
        NoValidModelError,
        match="out_of_sample_log_likelihood",
    ) as exc:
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
    {"configurations": [{}], "objective": "out_of_sample_log_likelihood"},
    {"configurations": [{}], "test_size": .5, "cutoff": "2026-01-05T04:00"},
])
def test_invalid_options(optimizer_records, options):
    with pytest.raises(ValueError):
        ModelOptimizer(*optimizer_records, timestamp="time", **options)


def test_discovered_mechanisms(monkeypatch):
    @dataclass(frozen=True)
    class NewMechanism(Mechanism):
        strength: float = 1.

    annotations = {
        **optimization.TemporalPointProcess.__init__.__annotations__,
        "extra": NewMechanism | None,
    }
    monkeypatch.setattr(
        optimization.TemporalPointProcess.__init__, "__annotations__",
        annotations,
    )
    mechanisms = optimization._mechanism_types()

    assert mechanisms["periodicity"] is Calendar
    assert mechanisms["extra"] is NewMechanism
    assert "mark_smoothing" not in mechanisms

    candidates, codes = optimization._candidates(
        None,
        {"extra": [None, NewMechanism()]},
    )
    assert codes.shape == (2, len(mechanisms))

    rows = [
        optimization._configuration_row(config)
        for config in candidates
    ]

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
    assert (
        directions["log_likelihood"]
        == directions["out_of_sample_log_likelihood"]
        == 1
    )
    assert "out_of_sample_bic" not in directions
    assert "exposure_hours" not in directions
    assert "n_parameters" not in directions


@pytest.fixture
def execution_records():
    origin = np.datetime64("2026-01-05T00:00", "us")

    return (
        pl.DataFrame(
            {"time": origin + np.arange(1, 5) * np.timedelta64(1, "h")},
        ),
        pl.DataFrame({
            "start": np.array([origin]),
            "end": np.array([origin + np.timedelta64(6, "h")]),
        }),
    )


def test_incremental_results(execution_records, monkeypatch, capsys):
    optimizer = ModelOptimizer(
        *execution_records,
        timestamp="time",
        configurations=[{}, {"trend": LinearTrend()}],
        trial_timeout=None,
        verbose=True,
    )
    original = optimization.execute_trial

    def interrupted(*args, **kwargs):
        if args[3]["trend"] is not None:
            assert optimizer.results.height == 1
            assert optimizer.model is not None
            raise KeyboardInterrupt

        return original(*args, **kwargs)

    monkeypatch.setattr(optimization, "execute_trial", interrupted)

    with pytest.raises(KeyboardInterrupt):
        optimizer.run()

    assert optimizer.results["status"].to_list() == ["completed"]
    assert optimizer.model.evaluate().bic == pytest.approx(
        optimizer.results["bic"][0],
    )
    assert "[2/2] Interrupted" in capsys.readouterr().err


def test_timeout_continues(execution_records, monkeypatch):
    optimizer = ModelOptimizer(
        *execution_records,
        timestamp="time",
        configurations=[{}, {"trend": LinearTrend()}],
        trial_timeout=1.,
    )
    original = optimization.execute_trial

    def time_out(*args, **kwargs):
        if args[3]["trend"] is None:
            raise TrialTimeout("Trial exceeded 1 second.")

        return original(*args, timeout=None)

    monkeypatch.setattr(optimization, "execute_trial", time_out)
    optimizer.run()

    assert optimizer.results["status"].to_list() == ["completed", "timeout"]
    assert optimizer.results["bic"].null_count() == 1
    assert optimizer.results["trial"].to_list() == [2, 1]


def test_all_timeouts(execution_records, monkeypatch):
    def time_out(*args, **kwargs):
        raise TrialTimeout("Trial exceeded deadline.")

    monkeypatch.setattr(optimization, "execute_trial", time_out)
    optimizer = ModelOptimizer(
        *execution_records,
        timestamp="time",
        configurations=[{}],
        trial_timeout=None,
    )

    with pytest.raises(NoValidModelError) as exc:
        optimizer.run()

    assert exc.value.results is optimizer.results
    assert optimizer.results["status"].to_list() == ["timeout"]


@pytest.mark.parametrize("timeout", [0, -1, np.inf, np.nan, True, "1"])
def test_invalid_timeout(execution_records, timeout):
    with pytest.raises(ValueError, match="trial_timeout"):
        ModelOptimizer(
            *execution_records,
            timestamp="time",
            configurations=[{}],
            trial_timeout=timeout,
        )


def test_no_out_of_sample_replay_for_bic(execution_records, monkeypatch):
    original = optimization.TemporalPointProcess.evaluate

    def evaluate(self, *args, **kwargs):
        assert not args and not kwargs

        return original(self)

    monkeypatch.setattr(optimization.TemporalPointProcess, "evaluate", evaluate)
    optimizer = ModelOptimizer(
        *execution_records,
        timestamp="time",
        configurations=[{}],
        objective="bic",
        test_size=.5,
        trial_timeout=None,
    ).run()

    assert optimizer.results["n_occurrences"][0] == 2
    assert "out_of_sample_log_likelihood" not in optimizer.results.columns


EXTENDED_ORIGIN = np.datetime64("2026-01-31T23:00", "us")


def extended_times(hours):
    return EXTENDED_ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


def test_optimizer_trend_subclasses(mocked_trials):
    records = pl.DataFrame({"time": extended_times([1, 2, 3, 6])})
    exposure = pl.DataFrame({
        "start": extended_times([0]),
        "end": extended_times([8]),
    })
    optimizer = ModelOptimizer(
        records, exposure,
        timestamp="time",
        search_space={"trend": [
            LinearTrend(regularization=1.),
            PiecewiseLinearTrend(knots=extended_times([4]), regularization=1.),
            CappedLinearTrend(cap=extended_times(4), regularization=1.),
        ]},
        trial_timeout=None,
    ).run()

    assert optimizer.results.height == 3
    assert set(optimizer.results["trend"].to_list()) == {
        "LinearTrend", "PiecewiseLinearTrend", "CappedLinearTrend",
    }
    assert optimizer.results["trend_knots"].null_count() == 2
    assert optimizer.results["trend_cap"].null_count() == 2
