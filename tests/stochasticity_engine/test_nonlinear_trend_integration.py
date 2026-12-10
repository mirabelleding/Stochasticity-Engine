from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.optimize import approx_fprime
from stochasticity_engine import (
    BatchArrival,
    Calendar,
    ChangePoint,
    LinearTrend,
    LogarithmicTrend,
    ModelOptimizer,
    PolynomialTrend,
    SaturatingTrend,
    TemporalPointProcess,
)
from stochasticity_engine.evaluation.likelihood import History, evaluate_history
from stochasticity_engine.evaluation.metrics import parameter_count
from stochasticity_engine.forecast.prediction import predict_process, prepare_future
from stochasticity_engine.inference.hawkes import prepare_hawkes
from stochasticity_engine.inference.process import fit_process
from stochasticity_engine.mechanisms.baseline_design import BaselineDesign

ORIGIN = np.datetime64("2026-02-01T00:00", "us")
TRENDS = (
    PolynomialTrend(regularization=2.),
    LogarithmicTrend(regularization=2.),
    SaturatingTrend(regularization=2.),
)


def times(hours):
    return ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


def history(hours, start, end):
    return History(
        times(hours), np.zeros(len(hours), dtype=np.int64),
        times([start]), times([end]), np.zeros(1, dtype=np.int64), {},
    )


@pytest.mark.parametrize("trend", TRENDS)
def test_nonlinear_fit_replay_and_hourly_forecast(trend):
    training = history([1, 1, 2, 3, 6], 0, 8)
    test = history([9, 9, 10], 8, 12)
    cuts = ChangePoint(times([5]), effect="both", regularization=2.)
    fitted = fit_process(
        *training[:5], (None,), {},
        trend=trend, changepoints=cuts,
        batch=BatchArrival(distribution="geometric"),
    )
    design, temporal = fitted.baseline_design, fitted.temporal
    assert parameter_count(fitted) == design.n_parameters + 2
    score = evaluate_history(
        fitted, training, test, trend=True, changepoints=np.asarray(cuts.dates),
    )
    assert np.isfinite(score.log_likelihood)
    future = prepare_future(fitted, times(9), times(12), trend=True)
    assert len(future.timestamps[future.first:]) > 4
    values, _ = design.matrices(future.timestamps)
    np.testing.assert_allclose(
        future.baseline[:, 0],
        temporal.rates[0] * np.exp(values @ temporal.params),
    )
    forecast = predict_process(
        fitted, times(9), times(12), trend=True, seed=7, n_simulations=40,
    )
    np.testing.assert_array_equal(forecast.cdf.time.values, times([9, 10, 11, 12]))
    np.testing.assert_array_equal(forecast.hourly_pmf.hour.values, times([9, 10, 11]))
    assert forecast.pmf.sum().item() == pytest.approx(1.)
    assert forecast.hourly_pmf.sizes["hour"] == 3
    assert forecast.intensity.sizes["time"] == 4


@pytest.mark.parametrize("trend", TRENDS)
def test_nonlinear_hawkes_gradient(trend):
    training = history([1, 2, 3, 6], 0, 8)
    calendar = Calendar(components=("month",), regularization=.3, smoothing=.2)
    design = BaselineDesign.create(training.starts, training.ends, calendar, trend, None)
    evaluate, _, _, _, _, _ = prepare_hawkes(*training[:5], 1, design=design)
    params = np.random.default_rng(7).normal(0., .2, design.size)
    vector = np.r_[0., params, .15, np.log(.4)]
    numerical = approx_fprime(vector, lambda x: evaluate(x)[0], 1e-6)
    np.testing.assert_allclose(evaluate(vector)[1], numerical, atol=1e-5, rtol=1e-5)


def test_nonlinear_optimizer_and_summary():
    records = pl.DataFrame({"time": times([1, 2, 3, 6])})
    exposure = pl.DataFrame({"start": times([0]), "end": times([8])})
    optimizer = ModelOptimizer(
        records, exposure, timestamp="time",
        search_space={"trend": [None, LinearTrend(), *TRENDS]},
    ).run()
    assert optimizer.results.height == 5
    assert optimizer.results["trend_degree"].null_count() == 4
    assert optimizer.results["trend_rate"].null_count() == 3
    assert optimizer.results["trend_tolerance"].null_count() == 2

    for trend in TRENDS:
        model = TemporalPointProcess(
            records, exposure, timestamp="time", trend=trend,
        ).fit()
        summary = model.summary()
        statistics = summary.sections["Model Statistics"]
        assert statistics["trend_form"] == type(trend).__name__
        assert statistics["trend_log_error_bound"] >= 0.
        assert "log_slope_per_hour" not in summary.sections["Trend Parameters"]
