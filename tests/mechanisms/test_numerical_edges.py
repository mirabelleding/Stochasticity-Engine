from __future__ import annotations

import numpy as np
import pytest
from stochasticity_engine import (
    LogarithmicTrend,
    PolynomialTrend,
    SaturatingTrend,
)
from stochasticity_engine.mechanisms.latent import filter_states
from stochasticity_engine.mechanisms.trend import (
    nonlinear_basis,
    nonlinear_grid,
    nonlinear_labels,
)

ORIGIN = np.datetime64("2026-01-05", "ns")


@pytest.mark.parametrize("trend, columns", [
    (PolynomialTrend(degree=3), 3),
    (LogarithmicTrend(), 1),
    (SaturatingTrend(), 1),
])
def test_empty_nonlinear_basis(trend, columns):
    values, derivatives = nonlinear_basis(
        trend, ORIGIN, 1.,
        np.array([], dtype="datetime64[ns]"),
    )

    assert values.shape == derivatives.shape == (0, columns)
    assert len(nonlinear_labels(trend)) == columns


@pytest.mark.parametrize("start, end", [
    (ORIGIN - np.timedelta64(1, "ns"), ORIGIN),
    (ORIGIN + np.timedelta64(1, "ns"), ORIGIN),
    (ORIGIN, np.datetime64("NaT", "ns")),
])
def test_invalid_nonlinear_grid_interval(start, end):
    with pytest.raises(ValueError, match="finite time after"):
        nonlinear_grid(PolynomialTrend(), ORIGIN, 1., start, end)


def test_nanosecond_mesh_accuracy():
    trend = PolynomialTrend(degree=3, tolerance=1e-4)
    scale = 1e-3 / 3600
    offsets = np.arange(0, 1_000_001, 1000)
    timestamps = ORIGIN + offsets.astype("timedelta64[ns]")
    values, _ = nonlinear_basis(trend, ORIGIN, scale, timestamps)
    normalized = offsets / 1_000_000
    expected = normalized[:, None] ** np.arange(1, 4)

    np.testing.assert_allclose(
        values,
        expected,
        atol=trend.tolerance,
        rtol=0.,
    )


def test_nonlinear_mesh_rejects_unrepresentable_knots():
    scale = 1e-9 / 3600
    end = ORIGIN + np.timedelta64(1, "ns")

    with pytest.raises(
        ValueError, match="timestamp precision or range",
    ):
        nonlinear_grid(
            PolynomialTrend(tolerance=.01),
            ORIGIN, scale, ORIGIN, end,
        )


def test_nonlinear_mesh_rejects_timestamp_overflow():
    origin = np.datetime64("1970-01-01", "us")
    end = origin + np.timedelta64(2**62 + 2**60, "us")
    scale = float((end - origin) / np.timedelta64(1, "h"))

    with pytest.raises(
        ValueError, match="mesh exceeds timestamp range",
    ):
        nonlinear_grid(
            SaturatingTrend(tolerance=.1),
            origin, scale, origin, end,
        )


def test_reducible_generator_survival_underflow():
    # All initial mass is in the state with the higher killing rate.
    # The slower-decaying state cannot be reached.
    q = np.zeros((2, 2))
    initial = np.array([1., 0.])
    likelihood, states = filter_states(
        q, initial,
        np.array([2.]),
        np.array([[800., 0.]]),
        np.zeros((2, 2)),
        return_states=True,
    )

    assert likelihood == pytest.approx(-1600.)
    np.testing.assert_array_equal(states, [[1., 0.], [1., 0.]])


@pytest.mark.parametrize("return_states", (False, True))
def test_impossible_latent_emission(return_states):
    likelihood, states = filter_states(
        np.zeros((2, 2)),
        np.array([1., 0.]),
        np.array([1.]),
        np.zeros((1, 2)),
        np.array([[0., 0.], [-np.inf, 0.]]),
        return_states=return_states,
    )
    shape = (2, 2) if return_states else (2,)

    assert np.isneginf(likelihood)
    assert states.shape == shape
    assert np.isnan(states).all()


@pytest.mark.parametrize("invalid", (np.nan, np.inf, -np.inf))
def test_reject_nonfinite_latent_initial_probabilities(invalid):
    with pytest.raises(
        FloatingPointError, match="Non-finite initial",
    ):
        filter_states(
            np.zeros((2, 2)),
            np.array([invalid, 0.]),
            np.array([1.]),
            np.zeros((1, 2)),
            np.zeros((2, 2)),
        )
