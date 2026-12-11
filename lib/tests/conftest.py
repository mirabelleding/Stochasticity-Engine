from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
import xarray as xr
from stochasticity_engine import TemporalPointProcess
from stochasticity_engine.core.outputs import Evaluation, Forecast
from stochasticity_engine.evaluation import optimizer
from stochasticity_engine.evaluation.summary import build_summary
from stochasticity_engine.inference.fit import ProcessFit

ORIGIN = np.datetime64("2026-01-05T00:00", "us")
END = ORIGIN + np.timedelta64(10, "h")


def pytest_addoption(parser):
    parser.addoption(
        "--lite",
        action="store_true",
        help="Exclude computationally intensive tests.",
    )


def pytest_configure(config):
    if config.getoption("--lite"):
        expression = config.option.markexpr
        config.option.markexpr = (
            (
                f"({expression}) and not intensive"
                if expression
                else "not intensive"
            )
        )


@pytest.fixture(scope="session")
def poisson_model():
    origin = np.datetime64("2026-01-05T00:00", "us")
    occurrences = pl.DataFrame({
        "time": origin + np.array([1, 2, 2, 3], dtype="timedelta64[h]"),
        "score": [1, 1, 2, 2],
    })
    exposure = pl.DataFrame({
        "start": np.array([origin]), "end": np.array(
            [origin + np.timedelta64(10, "h")],
        ),
    })
    model = (
        TemporalPointProcess(
            occurrences, exposure,
            timestamp="time",
            marks="score",
        )
        .fit()
    )
    model.result.temporal.rates.flags.writeable = False
    model.result.temporal.params.flags.writeable = False

    return model


@pytest.fixture(scope="session")
def forecast_output():
    origin = np.datetime64("2026-01-05T00:00", "us")
    times = origin + np.arange(3).astype("timedelta64[h]")
    pmf = xr.DataArray(
        [.25, .5, .25],
        dims=("count",),
        coords={"count": [0, 3, 6]},
    )
    hourly = xr.DataArray(
        [[.5, .5], [.75, .25]],
        dims=("hour", "count"),
        coords={"hour": times[:-1], "count": [0, 3]},
    )
    cdf = xr.DataArray([0., .5, .75], dims=("time",), coords={"time": times})
    intensity = xr.DataArray(
        [[.5], [.5], [.5]],
        dims=("time", "dimension"),
        coords={"time": times, "dimension": [None]},
    )
    marks = xr.DataArray(
        [[.3, .7]],
        dims=("dimension", "category"),
        coords={"dimension": [None], "category": ["a", "b"]},
    )

    return Forecast(
        pmf, hourly, cdf,
        intensity, intensity,
        {"score": marks},
        100,
    )


@pytest.fixture
def mocked_trials(monkeypatch):
    """Test search/selection/recording without numerical estimation or workers."""
    trial = Mock()

    def execute(model_type, data, options, config, out_of_sample, *, timeout):
        occurrences, exposure, testing_occurrences, testing_exposure = data
        index = trial.call_count
        n = occurrences.height
        hours = float(np.sum(
            (exposure["end"].to_numpy() - exposure["start"].to_numpy())
            / np.timedelta64(1, "h")
        ))
        ll = -100. + index
        training = Evaluation(
            1, n, n, hours,
            ll, 0., 0., ll,
            2 - 2 * ll,
            float(np.log(n) - 2 * ll),
        )
        testing = None
        diagnostics = {
            "status": "completed",
            "converged": True,
            "initialization_seconds": 0.,
            "fit_seconds": 0.,
            "evaluate_seconds": 0.,
            "iterations": 1,
            "objective_evaluations": 1,
            "gradient_evaluations": 1,
        }

        if out_of_sample:
            n = testing_occurrences.height
            ll = -50. + index
            hours = float(np.sum(
                ((
                    testing_exposure["end"].to_numpy()
                    - testing_exposure["start"].to_numpy()
                ))
                / np.timedelta64(1, "h")
            ))
            testing = Evaluation(1, n, n, hours, ll, 0., 0., ll, None, None)
            diagnostics["out_of_sample_evaluate_seconds"] = 0.

        model = Mock(spec=model_type)
        model.evaluate.return_value = training

        return model, diagnostics, training, testing

    trial.side_effect = execute
    monkeypatch.setattr(optimizer, "execute_trial", trial)

    return trial



@pytest.fixture(scope="session")
def summary():
    def build(temporal, *, batch=None, marks=None, **options):
        counts = np.array([8, 4])
        arrivals = np.array([4, 4]) if batch is not None else counts
        fitted = ProcessFit(
            ("a", "b"), END, 12, int(arrivals.sum()),
            temporal, marks or {}, batch, 0.,
        )

        return build_summary(
            fitted,
            observation_start=ORIGIN,
            event_counts=counts,
            arrival_counts=arrivals,
            exposure_hours=np.array([10., 5.]),
            **options,
        )

    return build
