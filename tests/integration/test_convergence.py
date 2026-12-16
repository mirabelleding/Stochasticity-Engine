from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.optimize import OptimizeResult
from stochasticity_engine import (
    Calendar,
    LinearTrend,
    ModelOptimizer,
    TemporalPointProcess,
)
from stochasticity_engine.core.errors import (
    ConvergenceError,
    ConvergenceWarning,
    NoValidModelError,
)
from stochasticity_engine.inference import deterministic


@pytest.fixture
def records():
    origin = np.datetime64("2026-01-01T00:00", "us")

    return (
        pl.DataFrame({
            "time": origin + np.array([1, 2, 4, 6], dtype="timedelta64[h]"),
        }),
        pl.DataFrame({
            "start": np.array([origin]),
            "end": np.array([origin + np.timedelta64(8, "h")]),
        }),
    )


def failure():
    return ConvergenceError("Estimation failed.", (
        OptimizeResult(
            success=False,
            status=4,
            message="Inequality constraints incompatible",
                       fun=100.,
                       nit=56,
                       nfev=60,
                       njev=56),
        OptimizeResult(
            success=False,
            status=8,
            message="Positive directional derivative",
                       fun=10.,
                       nit=80,
                       nfev=90,
                       njev=80),
    ))


@pytest.mark.parametrize("method", ("grid", "random", "bayesian"))
def test_failed_candidate_is_recorded(records, monkeypatch, method):
    fit = TemporalPointProcess.fit

    def fit_with_failure(self):
        if self.periodicity is not None:
            raise failure()

        return fit(self)

    monkeypatch.setattr(TemporalPointProcess, "fit", fit_with_failure)
    with pytest.warns(ConvergenceWarning) as warnings:
        optimizer = ModelOptimizer(
            *records,
            timestamp="time",
            method=method,
            seed=7,
            trial_timeout=None,
            search_space={
                "periodicity": [Calendar(), None],
                "trend": [None, LinearTrend()],
            },
            test_size=.5,
        ).run()
    table = optimizer.results
    failed = table.filter(pl.col("converged") == False)

    assert len(warnings) == 2
    assert table.height == 4
    assert failed.height == 2
    assert failed["bic"].null_count() == 2
    assert "out_of_sample_log_likelihood" not in failed.columns
    assert failed["out_of_sample_evaluate_seconds"].null_count() == 2
    assert failed["evaluate_seconds"].null_count() == 2
    assert failed["iterations"].to_list() == [136, 136]
    assert failed["message"].str.contains("status=8").all()
    assert table["periodicity"][0] is None
    assert optimizer.model.periodicity is None


def test_all_candidates_fail(records, monkeypatch):
    def fail(self):
        raise failure()

    monkeypatch.setattr(TemporalPointProcess, "fit", fail)
    optimizer = ModelOptimizer(
        *records,
        timestamp="time",
        configurations=[{}, {"periodicity": Calendar()}],
        trial_timeout=None,
    )

    with (
        pytest.warns(ConvergenceWarning),
        pytest.raises(NoValidModelError, match="finite 'bic'") as exc,
    ):
        optimizer.run()

    results = exc.value.results
    assert results is optimizer.results
    assert results.height == 2
    assert results["converged"].to_list() == [False, False]
    assert results.schema["bic"] == pl.Float64
    assert results["bic"].null_count() == 2

    with pytest.raises(RuntimeError, match="No fitted optimal model"):
        _ = optimizer.model


def test_unexpected_errors_propagate(records, monkeypatch):
    def fail(self):
        raise RuntimeError("Unexpected failure")

    monkeypatch.setattr(TemporalPointProcess, "fit", fail)

    with pytest.raises(RuntimeError, match="Unexpected failure"):
        ModelOptimizer(
            *records,
            timestamp="time",
            configurations=[{}],
            trial_timeout=None,
        ).run()


def test_deterministic_fit_remains_strict(records, monkeypatch):

    result = failure().attempts[0]
    monkeypatch.setattr(
        deterministic,
        "minimize",
        lambda *args, **kwargs: result,
    )

    with pytest.raises(ConvergenceError, match="status=4"):
        TemporalPointProcess(
            *records,
            timestamp="time",
            periodicity=Calendar(),
        ).fit()
