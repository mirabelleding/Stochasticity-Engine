from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from stochasticity_engine.inference.integrated_intensity import log_linear_integral
from stochasticity_engine.inference.log_likelihood import temporal_log_likelihood
from stochasticity_engine.mechanisms.baseline import fit_baseline
from stochasticity_engine.mechanisms.changepoints import (
    changepoint_index,
    split_exposure,
)
from stochasticity_engine.mechanisms.trend import elapsed_hours, linear_log_trend

ORIGIN = np.datetime64("2026-01-01T00:00:00", "h")


def hours(values):
    return ORIGIN + np.array(values, dtype="timedelta64[h]")


def test_changepoint_index():
    np.testing.assert_array_equal(changepoint_index(hours([-1, 0, 1, 2, 3, 4]), hours([0, 2, 4])), [0, 1, 1, 2, 2, 3])


@pytest.mark.parametrize("cuts", [[], [0, 6], [-2, 10], [1, 2, 4, 5]])
def test_split_exposure_conservation(cuts):
    starts, ends = hours([0, 4, 2]), hours([2, 6, 6])
    dimensions = np.array([0, 0, 1])
    a, b, d, regimes = split_exposure(starts, ends, dimensions, hours(cuts))
    np.testing.assert_array_equal(np.bincount(d, weights=(b-a)/np.timedelta64(1, "h")), [4, 4])
    assert np.all(a < b)
    np.testing.assert_array_equal(regimes, changepoint_index(a, hours(cuts)))
    np.testing.assert_array_equal(regimes, np.searchsorted(hours(cuts), b, side="left"))


def test_split_exposure_boundaries():
    a, b, d, regimes = split_exposure(hours([0, 2, 4]), hours([2, 4, 8]), np.array([0, 1, 0]), hours([2, 3, 4, 6]))
    np.testing.assert_array_equal(a, hours([0, 2, 3, 4, 6]))
    np.testing.assert_array_equal(b, hours([2, 3, 4, 6, 8]))
    np.testing.assert_array_equal(d, [0, 1, 1, 0, 0])
    np.testing.assert_array_equal(regimes, [0, 1, 2, 3, 4])


def test_split_preserves_nanosecond_changepoint():
    starts, ends = hours([0]), hours([1])
    cuts = starts.astype("datetime64[ns]") + np.timedelta64(1, "ns")
    a, b, _, _ = split_exposure(starts, ends, np.array([0]), cuts)
    assert a.dtype == b.dtype == np.dtype("datetime64[ns]")
    assert b[0] - a[0] == np.timedelta64(1, "ns")
    assert a[1] == cuts[0]


@pytest.mark.parametrize("slope", [-0.2, 0., 0.3])
def test_trend_changepoint_likelihood(slope):
    cuts = hours([2, 4])
    effects = np.array([0., np.log(2.), np.log(0.5)])
    starts, ends = hours([0, 5, 1, 0]), hours([3, 7, 6, 7])
    interval_dimensions = np.array([0, 0, 1, 2])
    a, b, d, regimes = split_exposure(starts, ends, interval_dimensions, cuts)
    weights = log_linear_integral(elapsed_hours(a, ORIGIN), (b-a)/np.timedelta64(1, "h"), slope, effects[regimes])
    weighted_exposure = np.bincount(d, weights=weights, minlength=3)
    event_times, event_dimensions = hours([0, 2, 6, 4]), np.array([0, 0, 0, 1])
    rates = fit_baseline(np.bincount(event_dimensions, minlength=3), weighted_exposure)
    event_log_multiplier = linear_log_trend(elapsed_hours(event_times, ORIGIN), slope) + effects[changepoint_index(event_times, cuts)]
    intensity = rates[event_dimensions] * np.exp(event_log_multiplier)
    compensator = rates * weighted_exposure
    likelihood = temporal_log_likelihood(intensity, compensator)

    reference = np.zeros(3)
    for start, end, dim in zip(elapsed_hours(starts, ORIGIN), elapsed_hours(ends, ORIGIN), interval_dimensions):
        reference[dim] += quad(lambda t: np.exp(slope*t + effects[np.searchsorted([2, 4], t, side="right")]), start, end, points=[c for c in [2, 4] if start < c < end])[0]
    np.testing.assert_allclose(weighted_exposure, reference, rtol=1e-12)
    np.testing.assert_allclose(compensator, [3, 1, 0])
    assert np.isfinite(likelihood)
    assert rates[2] == 0
