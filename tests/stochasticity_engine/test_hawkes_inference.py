from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.optimize import check_grad
from stochasticity_engine.inference.deterministic import fit_deterministic
from stochasticity_engine.inference.hawkes import (
    _spectral_radius,
    _spectral_radius_gradient,
    fit_hawkes,
    prepare_hawkes,
)
from stochasticity_engine.mechanisms.excitation import (
    excitation_gradient,
    excitation_terms,
    prepare_excitation,
)

ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def timestamps(hours):
    return ORIGIN + np.rint(np.asarray(hours) * 60).astype("timedelta64[m]")


@pytest.fixture
def data():
    return (
        timestamps([8, 1, 0, 1, 1, 5, 3, 7, 4]),
        np.array([0, 0, 0, 0, 1, 1, 1, 1, 0]),
        timestamps([4, 0, 3, 0, 7, 2, 0]),
        timestamps([9, 2, 6, 2, 10, 6, 2]),
        np.array([0, 0, 1, 1, 1, 2, 3]),
        4,
    )


@pytest.mark.parametrize(("cross", "beta"), tuple(product((False, True), (1e-8, 0.1, 1., 50.))))
def test_excitation_gradient(data, cross, beta):
    timeline = prepare_excitation(*data[:-1])
    shape = (4, 4) if cross else (4,)
    alpha = np.random.default_rng(3).uniform(0.1, 0.5, shape)
    weights = np.linspace(0.3, 1.5, len(data[0]))

    def loss(vector):
        event, integrated, _ = excitation_terms(
            *timeline, vector[:-1].reshape(shape), np.exp(vector[-1]),
        )
        return integrated.sum() - weights @ event

    def gradient(vector):
        amplitude, decay = excitation_gradient(
            *timeline, vector[:-1].reshape(shape), np.exp(vector[-1]), weights,
        )
        return np.r_[amplitude.ravel(), decay]

    vector = np.r_[alpha.ravel(), np.log(beta)]
    # Centered differences check small decay derivatives without cancellation from forward differences.
    for i in range(vector.size):
        step = np.zeros_like(vector)
        step[i] = 1e-5
        expected = (loss(vector + step) - loss(vector - step)) / 2e-5
        assert gradient(vector)[i] == pytest.approx(expected, abs=2e-8, rel=2e-5)


@pytest.mark.parametrize(("calendar", "trend", "cuts", "cross"), tuple(product((False, True), repeat=4)))
def test_joint_gradient(data, calendar, trend, cuts, cross):
    evaluate, _, params, _, _, _ = prepare_hawkes(
        *data, calendar=calendar, trend=trend,
        changepoints=timestamps([3.5]) if cuts else None, cross_excitation=cross,
    )
    rng = np.random.default_rng(8)
    vector = np.r_[rng.normal(0, 0.3, 4 + params.size),
                   rng.uniform(0.03, 0.2, 16 if cross else 4), np.log(0.7)]
    assert check_grad(lambda p: evaluate(p)[0], lambda p: evaluate(p)[1], vector) < 2e-5


@pytest.mark.parametrize("cross", (False, True))
def test_zero_excitation_matches_poisson(data, cross):
    fitted = fit_deterministic(*data, calendar=True, trend=True, changepoints=timestamps([3.5]))
    evaluate, log_scale, _, _, _, _ = prepare_hawkes(
        *data, calendar=True, trend=True, changepoints=timestamps([3.5]), cross_excitation=cross,
    )
    offsets = np.zeros(4)
    active = fitted.rates > 0
    offsets[active] = np.log(fitted.rates[active]) - log_scale[active]
    vector = np.r_[offsets, fitted.params, np.zeros(16 if cross else 4), 0.]
    loss, _ = evaluate(vector)
    assert loss == pytest.approx(-fitted.log_likelihood + 0.5 * (fitted.params[:31] @ fitted.params[:31]))


@pytest.mark.parametrize("cross", (False, True))
def test_fit(data, cross):
    fitted = fit_hawkes(*data, cross_excitation=cross)
    assert fitted.optimization.success
    assert fitted.beta > 0
    assert np.all(fitted.alpha >= 0)
    assert np.all(fitted.rates[2:] == 0)
    branching = fitted.alpha / fitted.beta
    radius = np.max(np.abs(np.linalg.eigvals(branching))) if cross else branching.max()
    assert radius < 1
    assert fitted.log_likelihood >= fit_deterministic(*data).log_likelihood - 1e-6
    event, integral, terminal = excitation_terms(*prepare_excitation(*data[:-1]), fitted.alpha, fitted.beta)
    hours = np.bincount(data[4], weights=(data[3]-data[2])/np.timedelta64(1, "h"), minlength=4)
    expected = np.log(fitted.rates[data[1]] + event).sum() - fitted.rates @ hours - integral.sum()
    assert fitted.log_likelihood == pytest.approx(expected)
    np.testing.assert_allclose(fitted.terminal_excitation, terminal)


def test_composed_fit(data):
    # Use a regularized calendar model with no unpenalized regime separation.
    result = fit_hawkes(*data, calendar=True, trend=True)
    assert result.optimization.success
    assert result.params.size == 32
    assert np.isfinite(result.log_likelihood)
    poisson = fit_deterministic(*data, calendar=True, trend=True)
    assert result.optimization.fun <= -poisson.log_likelihood + 0.5 * (poisson.params[:31] @ poisson.params[:31]) + 1e-5


@pytest.mark.parametrize("matrix", (
    np.array([[0.3, 0.6], [0.1, 0.4]]),
    np.array([[0.2, 1.2], [0.1, 0.1]]),
))
def test_stability_gradient(matrix):
    assert check_grad(
        lambda p: _spectral_radius(p.reshape(matrix.shape)),
        lambda p: _spectral_radius_gradient(p.reshape(matrix.shape)).ravel(),
        matrix.ravel(),
    ) < 1e-6


def test_stability_repeated_eigenvalue():
    gradient = _spectral_radius_gradient(np.eye(2) * 0.5)
    np.testing.assert_allclose(gradient, np.eye(2))


def test_fit_all_mechanisms(data):
    result = fit_hawkes(*data, calendar=True, trend=True, changepoints=timestamps([3.5]), cross_excitation=True)
    assert result.optimization.success
    assert result.params.size == 33
    assert _spectral_radius(result.alpha / result.beta) < 1
    assert np.isfinite(result.log_likelihood)
