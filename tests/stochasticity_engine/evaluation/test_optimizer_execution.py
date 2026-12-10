from time import sleep

import numpy as np
import polars as pl
import pytest

from stochasticity_engine import Calendar, LinearTrend, ModelOptimizer
from stochasticity_engine.core.errors import NoValidModelError
from stochasticity_engine.evaluation import optimizer as optimization
from stochasticity_engine.evaluation._trial import TrialTimeout, execute_trial
from stochasticity_engine.inference.deterministic import prepare_baseline_integral
from stochasticity_engine.mechanisms.baseline_design import BaselineDesign


@pytest.fixture
def records():
    origin = np.datetime64("2026-01-05T00:00", "us")
    return (
        pl.DataFrame({"time": origin + np.arange(1, 5) * np.timedelta64(1, "h")}),
        pl.DataFrame({
            "start": np.array([origin]),
            "end": np.array([origin + np.timedelta64(6, "h")]),
        }),
    )


def test_incremental_results(records, monkeypatch, capsys):
    optimizer = ModelOptimizer(
        *records, timestamp="time", configurations=[{}, {"trend": LinearTrend()}],
        trial_timeout=None, verbose=True,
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
    assert optimizer.model.evaluate().bic == pytest.approx(optimizer.results["bic"][0])
    assert "[2/2] Interrupted" in capsys.readouterr().err


def test_timeout_continues(records, monkeypatch):
    optimizer = ModelOptimizer(
        *records, timestamp="time", configurations=[{}, {"trend": LinearTrend()}],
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


class SlowModel:
    def __init__(self, *args, **kwargs):
        sleep(10.)


def test_worker_timeout():
    with pytest.raises(TrialTimeout):
        execute_trial(SlowModel, (None,) * 4, {}, {}, False, timeout=.1)


def test_all_timeouts(records, monkeypatch):
    def time_out(*args, **kwargs):
        raise TrialTimeout("Trial exceeded deadline.")

    monkeypatch.setattr(optimization, "execute_trial", time_out)
    optimizer = ModelOptimizer(*records, timestamp="time", configurations=[{}])

    with pytest.raises(NoValidModelError) as exc:
        optimizer.run()

    assert exc.value.results is optimizer.results
    assert optimizer.results["status"].to_list() == ["timeout"]


def test_worker_success(records):
    optimizer = ModelOptimizer(*records, timestamp="time", configurations=[{}])
    assert optimizer._trial_timeout == 120.
    optimizer.run()
    assert optimizer.results["status"].to_list() == ["completed"]
    assert optimizer.model.evaluate().bic == pytest.approx(optimizer.results["bic"][0])


@pytest.mark.parametrize("timeout", [0, -1, np.inf, np.nan, True, "1"])
def test_invalid_timeout(records, timeout):
    with pytest.raises(ValueError, match="trial_timeout"):
        ModelOptimizer(*records, timestamp="time", configurations=[{}], trial_timeout=timeout)


def test_no_out_of_sample_replay_for_bic(records, monkeypatch):
    original = optimization.TemporalPointProcess.evaluate

    def evaluate(self, *args, **kwargs):
        assert not args and not kwargs
        return original(self)

    monkeypatch.setattr(optimization.TemporalPointProcess, "evaluate", evaluate)
    optimizer = ModelOptimizer(
        *records, timestamp="time", configurations=[{}], objective="bic", test_size=.5,
        trial_timeout=None,
    ).run()
    assert optimizer.results["n_occurrences"][0] == 2
    assert "out_of_sample_log_likelihood" not in optimizer.results.columns


@pytest.mark.parametrize("calendar, trend", [(False, False), (True, False), (False, True), (True, True)])
def test_integral_without_gradient(calendar, trend):
    start = np.datetime64("2026-01-05T00:00", "us")
    starts = np.array([start])
    ends = starts + np.timedelta64(8, "h")
    integral, _, _ = prepare_baseline_integral(
        starts, ends, np.array([0]), np.array([2.]), calendar=calendar, trend=trend,
    )
    params = np.linspace(-.1, .1, 31 * calendar + trend)
    log_rates = np.array([-.2])
    expected = integral(params, log_rates)
    actual = integral(params, log_rates, gradient=False)
    np.testing.assert_allclose(actual[0], expected[0])
    np.testing.assert_allclose(actual[2], expected[2])
    assert actual[1].size == 0


def test_design_integral_without_gradient():
    starts = np.array([np.datetime64("2026-01-05T00:00", "us")])
    ends = starts + np.timedelta64(8, "h")
    design = BaselineDesign.create(
        starts, ends, Calendar(components=("hour",)), LinearTrend(), None,
    )
    integrate, _, _ = prepare_baseline_integral(
        starts, ends, np.array([0]), np.array([2.]), design=design,
    )
    params = np.linspace(-.1, .1, design.size)
    expected = integrate(params, np.array([-.2]))
    actual = integrate(params, np.array([-.2]), gradient=False)
    np.testing.assert_allclose(actual[0], expected[0])
    np.testing.assert_allclose(actual[2], expected[2])
    assert actual[1].size == 0
