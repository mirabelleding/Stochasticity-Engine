from __future__ import annotations

import numpy as np
import pytest
from stochasticity_engine import (
    BatchArrival,
    Calendar,
    CappedLinearTrend,
    ChangePoint,
    LinearTrend,
    PiecewiseLinearTrend,
)
from stochasticity_engine.evaluation.likelihood import History, evaluate_history
from stochasticity_engine.evaluation.metrics import parameter_count
from stochasticity_engine.forecast.prediction import (
    expected_intensity,
    prepare_future,
)
from stochasticity_engine.inference.fit import fit_process
from stochasticity_engine.mechanisms.baseline import prepare_design_integral
from stochasticity_engine.mechanisms.batch import prepare_batches

ORIGIN = np.datetime64("2026-01-31T23:00", "us")


def times(hours):
    return ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


def history(hours, start, end):
    return History(
        times(hours), np.zeros(len(hours), dtype=np.int64),
        times([start]), times([end]), np.zeros(1, dtype=np.int64), {},
    )


@pytest.mark.intensive
@pytest.mark.parametrize("trend", [
    LinearTrend(regularization=1.),
    PiecewiseLinearTrend(knots=times([4]), regularization=1.),
    CappedLinearTrend(cap=times(4), regularization=1.),
])
@pytest.mark.parametrize("effect", ("level", "slope", "both"))
def test_fit_replay_forecast(trend, effect):
    training, test = history(
        [1, 1, 2, 3, 6],
        0, 8,
    ), history(
        [9, 9, 9, 10],
        8, 12,
    )
    calendar = Calendar(
        components=("weekday", "hour", "month"),
        regularization=2.,
        smoothing=.5,
    )
    cuts = ChangePoint(times([5]), effect=effect, regularization=1.)
    fitted = fit_process(
        *training[:5], (None,), {},
        periodicity=calendar,
        trend=trend,
        changepoints=cuts,
        batch=BatchArrival(distribution="geometric"),
    )
    design, temporal = fitted.baseline_design, fitted.temporal
    assert design is not None
    assert (
        parameter_count(fitted, calendar=True)
        == design.n_parameters + 2
    )

    for records in (training, test):
        mask, _ = prepare_batches(
            records.timestamps,
            records.event_dimensions,
        )
        values, _ = design.matrices(records.timestamps[mask])
        integrate, _, _ = prepare_design_integral(
            design,
            records.starts,
            records.ends,
            records.interval_dimensions,
            np.zeros(1),
        )
        log_rates = np.log(temporal.rates)
        _, _, compensator = integrate(temporal.params, log_rates)
        expected = (
            (values @ temporal.params + log_rates[0]).sum()
            - compensator.sum()
        )

        if records is training:
            assert fitted.temporal_log_likelihood == pytest.approx(
                expected,
                abs=1e-8,
            )

        else:
            score = evaluate_history(
                fitted, training, test,
                calendar=True,
                trend=True,
                changepoints=np.asarray(cuts.dates),
            )
            assert score.temporal_log_likelihood == pytest.approx(
                expected,
                abs=1e-8,
            )
            assert np.isfinite(score.log_likelihood)

    future = prepare_future(
        fitted,
        times(9),
        times(12),
        calendar=True,
        trend=True,
    )
    values, slopes = design.matrices(future.timestamps)
    np.testing.assert_allclose(
        future.baseline[:, 0],
        temporal.rates[0] * np.exp(values @ temporal.params),
    )
    np.testing.assert_allclose(
        future.interval_slopes,
        slopes[:-1] @ temporal.params,
    )
    np.testing.assert_allclose(
        expected_intensity(future),
        future.baseline[future.first:],
    )


def test_regularized_empty_final_regime():
    training = history([1, 2, 3], 0, 8)
    fitted = fit_process(
        *training[:5], (None,), {},
        changepoints=ChangePoint(times([4]), regularization=1.),
    )
    coefficient = fitted.temporal.params.item()
    assert -5. < coefficient < 0.
    assert np.isfinite(fitted.log_likelihood)
