from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import check_grad
from stochasticity_engine.inference.integrated_intensity import (
    calendar_weighted_exposure,
)
from stochasticity_engine.inference.log_likelihood import temporal_log_likelihood
from stochasticity_engine.inference.optimization import calendar_objective, fit_calendar


def test_weighted_exposure():
    exposure = np.zeros((2, 7, 24))
    exposure[:, 0, 9] = [2, 3]
    exposure[:, 1, 10] = [1, 4]
    multiplier = np.ones((7, 24))
    multiplier[0, 9] = 2
    multiplier[1, 10] = 3
    np.testing.assert_allclose(calendar_weighted_exposure(exposure, multiplier), [7, 18])


@pytest.mark.parametrize('regularization', [0., 1., 2.])
def test_objective_gradient(regularization):
    rng = np.random.default_rng(77)
    exposure = rng.uniform(0.5, 5, (3, 7, 24))
    exposure[:, 2, 8] = 0
    counts = rng.poisson(exposure)
    counts[2] = 0
    totals = counts.sum(axis=(1, 2))
    observed = counts.sum(axis=0)
    log_exposure = np.full_like(exposure, -np.inf)
    np.log(exposure, out=log_exposure, where=exposure > 0)
    args = (totals, observed, log_exposure, regularization)
    params = rng.normal(0, 0.2, 31)
    error = check_grad(
        lambda p: calendar_objective(p, *args)[0],
        lambda p: calendar_objective(p, *args)[1],
        params,
    )
    assert error < 0.001


def test_uniform_calendar_reduces_to_baseline():
    exposure = np.full((3, 7, 24), 2.)
    counts = np.broadcast_to(np.array([2, 4, 0])[:, None, None], exposure.shape)
    rates, multiplier, result = fit_calendar(counts, exposure)
    assert result.success
    assert result.x.shape == (31,)
    np.testing.assert_allclose(rates, [1, 2, 0])
    np.testing.assert_allclose(multiplier, 1)


def test_fit_nonuniform_sparse_calendar():
    exposure = np.zeros((3, 7, 24))
    exposure[:, 0, 9:11] = [[20, 20], [10, 10], [15, 15]]
    counts = np.zeros_like(exposure, dtype=int)
    counts[:, 0, 9:11] = [[3, 30], [1, 15], [0, 0]]
    rates, multiplier, result = fit_calendar(counts, exposure)
    assert result.success
    assert rates[2] == 0
    assert multiplier[0, 10] > multiplier[0, 9]
    compensator = rates * calendar_weighted_exposure(exposure, multiplier)
    np.testing.assert_allclose(compensator, counts.sum(axis=(1, 2)))
    likelihood = temporal_log_likelihood(rates[:, None, None] * multiplier, compensator, counts=counts)
    constant_rates = counts.sum(axis=(1, 2)) / exposure.sum(axis=(1, 2))
    constant_ll = temporal_log_likelihood(constant_rates[:, None, None], counts.sum(), counts=counts)
    assert likelihood > constant_ll
    assert np.isfinite(likelihood)
    assert np.max(np.abs(result.jac)) < 1e-3
