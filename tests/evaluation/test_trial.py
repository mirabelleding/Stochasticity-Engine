from __future__ import annotations

from time import sleep
from typing import Any

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import ModelOptimizer, TemporalPointProcess
from stochasticity_engine.core._types import ModelOptions
from stochasticity_engine.evaluation._trial import TrialTimeout, execute_trial


@pytest.fixture
def records():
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


class SlowModel(TemporalPointProcess):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        sleep(10.)
        super().__init__(*args, **kwargs)


def test_worker_timeout(records):
    occurrences, exposure = records
    options: ModelOptions = {
        "timestamp": "time",
        "dimension": None,
        "marks": None,
        "mark_support": None,
        "mark_smoothing": 0.,
    }

    with pytest.raises(TrialTimeout):
        execute_trial(
            SlowModel, (occurrences, exposure, None, None), options,
            {}, False,
            timeout=.1,
        )


def test_worker_success(records):
    optimizer = ModelOptimizer(*records, timestamp="time", configurations=[{}])
    assert optimizer._trial_timeout == 120.

    optimizer.run()
    assert optimizer.results["status"].to_list() == ["completed"]
    assert optimizer.model.evaluate().bic == pytest.approx(
        optimizer.results["bic"][0],
    )
