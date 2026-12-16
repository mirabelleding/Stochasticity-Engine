from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import Calendar, ModelOptimizer
from stochasticity_engine.core.errors import NoValidModelError
from stochasticity_engine.evaluation import optimizer as optimization
from stochasticity_engine.evaluation._trial import TrialTimeout


@pytest.fixture
def records():
    origin = np.datetime64("2026-01-05", "us")
    occurrences = pl.DataFrame({
        "time": origin + np.arange(1, 4) * np.timedelta64(1, "h"),
    })
    exposure = pl.DataFrame({
        "start": np.array([origin]),
        "end": np.array([origin + np.timedelta64(4, "h")]),
    })

    return occurrences, exposure


@pytest.mark.parametrize("options, error, message", [
    (
        {"configurations": [{"unknown": None}]},
        ValueError,
        "Unknown configuration mechanism",
    ),
    (
        {"configurations": [{"periodicity": True}]},
        TypeError,
        "periodicity must be Calendar or None",
    ),
    (
        {
            "configurations": [{}],
            "verbose": "true",
        },
        TypeError,
        "verbose must be a boolean",
    ),
])
def test_invalid_optimizer_configuration(
    records, options, error, message,
):
    with pytest.raises(error, match=message):
        ModelOptimizer(*records, timestamp="time", **options)


def test_dashboard_ready_and_finished(records):
    optimizer = ModelOptimizer(
        *records,
        timestamp="time",
        configurations=[{}],
        trial_timeout=None,
    )
    assert "Ready" in optimizer._repr_html_()
    assert "0/1 trials finished" in optimizer._repr_html_()

    optimizer.run()
    assert "Finished" in optimizer._repr_html_()
    assert "1/1 trials finished" in optimizer._repr_html_()


def test_dashboard_incomplete_after_interruption(
    records, monkeypatch,
):
    optimizer = ModelOptimizer(
        *records,
        timestamp="time",
        configurations=[{}, {"periodicity": Calendar()}],
        method="grid",
        trial_timeout=None,
    )
    execute = optimization.execute_trial
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1

        if calls == 2:
            raise KeyboardInterrupt

        return execute(*args, **kwargs)

    monkeypatch.setattr(optimization, "execute_trial", interrupt)

    with pytest.raises(KeyboardInterrupt):
        optimizer.run()

    assert optimizer.results.height == 1
    assert "Incomplete" in optimizer._repr_html_()
    assert "1/2 trials finished" in optimizer._repr_html_()


def test_dashboard_no_valid_model(records, monkeypatch):
    optimizer = ModelOptimizer(
        *records,
        timestamp="time",
        configurations=[{}],
        trial_timeout=None,
    )

    def timeout(*args, **kwargs):
        raise TrialTimeout("Trial exceeded its budget")

    monkeypatch.setattr(optimization, "execute_trial", timeout)

    with pytest.raises(NoValidModelError):
        optimizer.run()

    assert optimizer.results["status"].to_list() == ["timeout"]
    assert "No valid model" in optimizer._repr_html_()
    assert "1/1 trials finished" in optimizer._repr_html_()
