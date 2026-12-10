from __future__ import annotations

import numpy as np
import pytest
from stochasticity_engine.inference.log_likelihood import temporal_log_likelihood
from stochasticity_engine.mechanisms.baseline import fit_baseline


def test_baseline_mle():
    np.testing.assert_allclose(
        fit_baseline(np.array([4, 1, 0]), np.array([4., 3., 3.])),
        [1., 1 / 3, 0.],
    )


def test_temporal_log_likelihood():
    intensity = np.array([0.5, 1., 2.])
    compensator = np.array([1., 2.])
    assert temporal_log_likelihood(intensity, compensator) == pytest.approx(-3.)


def test_aggregated_log_likelihood_matches_eventwise():
    counts = np.array([4, 1, 0])
    hours = np.array([4., 3., 3.])
    rates = fit_baseline(counts, hours)
    compensator = rates * hours

    aggregated = temporal_log_likelihood(rates, compensator, counts=counts)
    eventwise = temporal_log_likelihood(np.repeat(rates, counts), compensator)

    assert aggregated == pytest.approx(-5. - np.log(3.))
    assert aggregated == pytest.approx(eventwise)


def test_zero_rate_without_events():
    assert temporal_log_likelihood(
        np.array([0.]), 0., counts=np.array([0]),
    ) == 0.


def test_zero_rate_with_event():
    assert temporal_log_likelihood(np.array([0.]), 0.) == -np.inf


def test_mle_maximizes_log_likelihood():
    counts = np.array([4, 1, 0])
    hours = np.array([4., 3., 3.])
    rates = fit_baseline(counts, hours)
    optimum = temporal_log_likelihood(rates, rates * hours, counts=counts)

    for candidate in (rates * 0.5, rates * 1.5, rates + 0.1):
        assert optimum > temporal_log_likelihood(
            candidate, candidate * hours, counts=counts,
        )
