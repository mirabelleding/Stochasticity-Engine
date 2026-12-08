from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from stochasticity_engine.inference.integrated_intensity import log_linear_integral
from stochasticity_engine.mechanisms.trend import elapsed_hours, linear_log_trend


def test_elapsed_hours():
    origin = np.datetime64("2026-01-01T00:00:00", "ns")
    times = origin + np.array([0, 1, 1_800_000_000_000], dtype="timedelta64[ns]")
    np.testing.assert_allclose(elapsed_hours(times, origin), [0, 1e-9 / 3600, 0.5], atol=0)


@pytest.mark.parametrize("slope", [-0.5, 0.0, 0.5])
def test_linear_log_trend(slope):
    np.testing.assert_allclose(linear_log_trend(np.array([0., 1., 2.]), slope), [0, slope, 2 * slope])


@pytest.mark.parametrize("slope", [-2., -0.1, -1e-12, 0., 1e-12, 0.1, 2.])
def test_log_linear_integral(slope):
    starts = np.array([0., 0.5, 3.])
    durations = np.array([0.25, 2., 1.5])
    multipliers = np.array([-0.7, 0., 0.8])
    expected = [
        quad(lambda t: np.exp(c + slope * t), a, a + dt)[0]
        for a, dt, c in zip(starts, durations, multipliers)
    ]
    np.testing.assert_allclose(
        log_linear_integral(starts, durations, slope, multipliers), expected, rtol=1e-12
    )


def test_constant_integral():
    durations = np.array([0.25, 2., 3.])
    np.testing.assert_array_equal(log_linear_integral(np.array([0., 5., 20.]), durations, 0.), durations)


def test_tiny_interval():
    duration = np.array([1e-9 / 3600])
    np.testing.assert_allclose(log_linear_integral(np.array([1.]), duration, 0.1), np.exp(0.1) * duration, rtol=1e-12, atol=0)


@pytest.mark.parametrize("slope, start", [(1000., -1.), (-1000., 0.)])
def test_large_exponent_change(slope, start):
    np.testing.assert_allclose(log_linear_integral(np.array([start]), np.array([1.]), slope), [0.001], rtol=1e-12)
