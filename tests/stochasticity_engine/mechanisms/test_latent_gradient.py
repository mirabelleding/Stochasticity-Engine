from itertools import product

import numpy as np
import pytest
from stochasticity_engine.inference.latent import prepare_latent
from stochasticity_engine.inference.latent_parameters import prepare_latent_parameters
from stochasticity_engine.mechanisms.latent_gradient import filter_gradient
from stochasticity_engine.mechanisms.latent_state import (
    filter_states,
    generator,
    stationary_distribution,
)


def timestamps(hours):
    return (
        np.datetime64("2024-01-01", "ns")
        + (np.asarray(hours) * 3.6e12).astype("timedelta64[ns]")
    )


@pytest.mark.parametrize("slope", (-.3, 0., .25))
def test_filter_gradient_matches_reference(slope):
    q = generator(np.array([
        [0., .1, .3], [.2, 0., .4], [.3, .2, 0.],
    ]))
    durations = np.array([.5, 2., 1., 8.])
    hazards = np.array([
        [.1, .4, 1.2], [.5, 1., 2.], [0., 0., 0.], [.3, .7, 1.3],
    ])
    emissions = np.random.default_rng(4).normal(size=(5, 3))
    result = filter_gradient(q, durations, hazards, emissions, slope=slope, trend=True)
    expected, _ = filter_states(
        q, stationary_distribution(q), durations, hazards, emissions,
        slope=slope,
    )
    assert result.log_likelihood == pytest.approx(expected, abs=1e-7)
    np.testing.assert_allclose(result.emissions.sum(axis=1), 1., atol=1e-10)

    def likelihood(s):
        ll, _ = filter_states(
            q, stationary_distribution(q), durations, hazards, emissions,
            slope=s,
        )

        return ll

    step = 1e-4
    expected_slope = (likelihood(slope + step) - likelihood(slope - step)) / (2 * step)
    assert result.slope == pytest.approx(expected_slope, rel=2e-5, abs=1e-5)


@pytest.mark.parametrize("common", (100., 1e6))
def test_gradient_large_common_hazard(common):
    q = generator(np.array([[0., .1], [.2, 0.]]))
    durations = np.array([1., 1.])
    hazards = np.array([[common, common + 1.], [common, common + 1.]])
    emissions = np.zeros((3, 2))
    result = filter_gradient(q, durations, hazards, emissions, slope=.1, trend=True)
    expected, _ = filter_states(
        q, stationary_distribution(q), durations, hazards, emissions, slope=.1,
    )
    assert result.log_likelihood == pytest.approx(expected, abs=1e-7)
    np.testing.assert_allclose(
        result.hazards.sum(axis=1), -np.expm1(.1) / .1,
    )
    assert np.isfinite(result.generator).all()
    assert np.isfinite(result.slope)


@pytest.mark.parametrize(
    ("calendar", "trend", "cross", "modulate_marks"),
    tuple(product((False, True), repeat=4)),
)
def test_composed_gradient(calendar, trend, cross, modulate_marks):
    times = timestamps([5., 1., 1., 3., 1., 4.6, .2, 2.])
    dimensions = np.array([0, 1, 0, 1, 0, 1, 0, 0])
    starts = timestamps([0., 0., 4., 1.])
    ends = timestamps([3., 6., 6., 3.])
    interval_dimensions = np.array([0, 1, 0, 2])
    mask = np.array([True, True, True, True, False, True, True, True])
    codes = (np.array([0, 1, 1, 0, 2, 1, 0, 1]), np.array([1, 0, 0, 1, 0, 1, 1, 0]))
    cuts = timestamps([2.5, 4.])
    evaluate, _, _, _ = prepare_latent(
        times, dimensions, starts, ends, interval_dimensions, 3,
        calendar=calendar, trend=trend, changepoints=cuts,
        arrival_mask=mask, mark_codes=codes, excitation=True,
    )
    totals = np.bincount(dimensions[mask], minlength=3)
    exposure = np.array([5., 6., 2.])
    unpack, penalty, _, constraints, initialize, pullback = prepare_latent_parameters(
        dimensions, totals, exposure, 3, 31 * calendar + int(trend) + len(cuts),
        modulate_baseline=True, modulate_marks=modulate_marks,
        calendar=calendar, mark_codes=codes, n_categories=(4, 2),
        excitation=True, cross_excitation=cross,
        regularization=.7, mark_regularization=.5, return_gradient=True,
    )
    vector = initialize(3., 10., .7)
    vector += np.random.default_rng(5).uniform(.01, .08, len(vector))
    parameters = unpack(vector)
    ll, gradients = evaluate(*parameters, gradient=True)
    expected_ll, _ = evaluate(*parameters)
    assert ll == pytest.approx(expected_ll, abs=1e-7)
    analytical = pullback(vector, parameters, gradients)

    def objective(p):
        likelihood, _ = evaluate(*unpack(p), gradient=True)

        return -likelihood + penalty(p)

    numerical = np.empty_like(vector)

    for i in range(len(vector)):
        step = np.zeros_like(vector)
        step[i] = 1e-5
        numerical[i] = (objective(vector + step) - objective(vector - step)) / 2e-5

    np.testing.assert_allclose(analytical, numerical, rtol=1e-4, atol=1e-6)

    if cross:
        constraint = constraints[0]
        expected = np.empty_like(vector)

        for i in range(len(vector)):
            step = np.zeros_like(vector)
            step[i] = 1e-5
            expected[i] = (constraint["fun"](vector + step) - constraint["fun"](vector - step)) / 2e-5

        np.testing.assert_allclose(constraint["jac"](vector), expected, atol=1e-7)
