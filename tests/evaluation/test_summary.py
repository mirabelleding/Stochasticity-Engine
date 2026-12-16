from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from stochasticity_engine import ModelSummary
from stochasticity_engine.inference.deterministic import DeterministicFit
from stochasticity_engine.inference.fit import MarkDistribution
from stochasticity_engine.inference.hawkes import HawkesFit
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.mechanisms.batch import BatchFit

ORIGIN = np.datetime64("2026-01-05T00:00", "us")
END = ORIGIN + np.timedelta64(10, "h")


def test_baseline_summary(summary):
    temporal = DeterministicFit(
        np.array([.8, .8]),
        np.empty(0),
        -12.,
        ORIGIN, 1., None,
    )
    result = summary(temporal)

    assert isinstance(result, ModelSummary)
    assert result.sections["Model Statistics"]["aic"] == 28.
    assert result.sections["Model Statistics"]["exposure_hours"] == 15.

    np.testing.assert_allclose(
        result.sections["Baseline Parameters"]["empirical_arrival_rate"],
        [.8, .8],
    )
    assert result.sections["Optimization Diagnostics"]["method"] == "Analytical"
    assert result.filtered_states is None


def test_calendar_trend_changepoint(summary):
    params = np.r_[np.arange(31) / 10, .5, -.7]
    temporal = DeterministicFit(
        np.array([.8, .8]),
        params,
        -12.,
        ORIGIN, 10., None,
    )
    cut = ORIGIN + np.timedelta64(5, "h")
    result = summary(temporal, calendar=True, trend=True, changepoints=(cut,))

    np.testing.assert_allclose(
        result.sections["Weekday Effects"]["coefficient"],
        params[:7],
    )
    np.testing.assert_allclose(
        result.sections["Hourly Effects"]["multiplier"],
        np.exp(params[7:31]),
    )

    assert result.sections["Trend Parameters"]["log_slope_per_hour"] == .05
    np.testing.assert_allclose(
        result.sections["Changepoint Effects"]["multiplier"],
        np.exp([0., -.7]),
    )


@pytest.mark.parametrize("cross", (False, True))
def test_batch_adjusted_branching(cross, summary):
    alpha = np.array([[.1, .2], [.3, .1]]) if cross else np.array([.1, .2])
    temporal = HawkesFit(
        np.array([.4, .8]),
        np.empty(0),
        alpha, 1.,
        -10.,
        np.zeros(2),
        ORIGIN, 1., None,
    )
    batch = BatchFit(np.array([1, 2]), np.array([[0., 1.], [1., 0.]]), 0.)
    result = summary(temporal, batch=batch)
    table = result.sections["Excitation Parameters"]
    expected = alpha * [2., 1.]

    np.testing.assert_allclose(
        table["offspring_arrivals_per_arrival"],
        expected.ravel(),
    )
    rho = np.max(
        np.abs(np.linalg.eigvals(expected)),
    ) if cross else expected.max()

    assert (
        result.sections["Excitation Statistics"]["effective_spectral_radius"]
        == pytest.approx(rho)
    )
    assert (
        result.sections["Excitation Statistics"]["half_life_hours"]
        == pytest.approx(np.log(2))
    )


def test_latent_and_mark_summary(summary):
    q = np.array([[-.1, .1], [.2, -.2]])
    probabilities = np.array([[[.2, .8], [.3, .7]], [[.6, .4], [.1, .9]]])
    optimizer = OptimizeResult(
        x=np.zeros(4),
        fun=10.,
        nit=2,
        nfev=3,
        njev=3,
        success=True,
        message="ok",
    )
    temporal = LatentFit(
        np.array([.4, .8]), np.empty(0), q, np.array([1., 2.]),
        (probabilities,), None, None, None, -12., -10.,
        np.array([ORIGIN, END]),
        np.array(
            [[.5, .5], [.3, .7]],
        ),
        ORIGIN,
        1.,
        optimizer,
    )
    result = summary(
        temporal,
        marks={"score": MarkDistribution(("1", "2"), probabilities)},
        modulate_baseline=True,
    )
    table = result.sections["Latent State Parameters"]

    np.testing.assert_allclose(table["stationary_probability"], [2/3, 1/3])
    np.testing.assert_allclose(table["expected_holding_hours"], [10., 5.])
    np.testing.assert_allclose(table["terminal_filtered_probability"], [.3, .7])
    np.testing.assert_allclose(
        result.sections["Mark Distribution: score"]["probability"],
        probabilities.ravel(),
    )
    assert result.filtered_states.dims == ("time", "state")
    assert result.sections["Optimization Diagnostics"]["converged"]
