from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from scipy.special import exprel, hyp1f1

from stochasticity_engine.forecast.simulation import simulate_arrivals, simulate_paths
from stochasticity_engine.mechanisms.latent_gradient import _step_agreement
from stochasticity_engine.mechanisms.numerical import exposure_rates, integrate_design
from stochasticity_engine.mechanisms.small_matrices import small_expm


@pytest.mark.parametrize("size", (2, 3, 4, 6, 9, 12))
@pytest.mark.parametrize("rate", (1e-8, .5, 10., 1000.))
def test_small_exponential(size, rate):
    rng = np.random.default_rng(7)
    matrices = rng.uniform(0., rate, (12, size, size))
    diagonal = np.arange(size)
    matrices[:, diagonal, diagonal] = 0.
    matrices[:, diagonal, diagonal] = -(
        matrices.sum(axis=2) + rng.uniform(0., rate, (12, size))
    )
    np.testing.assert_allclose(
        small_expm(matrices), expm(matrices), rtol=2e-12, atol=1e-14,
    )


@pytest.mark.parametrize("matrix", [
    [[-1., 0.], [0., -1.]],
    [[-1., 1.], [0., -1.]],
    [[-1., 1.], [1e-20, -1.]],
    [[-128., 0.], [1., -1.]],
    [[0., -1.], [1., 0.]],
    [[-1000., 1000.], [.001, -.001]],
])
def test_two_state_degenerate_and_fallback(matrix):
    matrix = np.array(matrix)
    np.testing.assert_allclose(
        small_expm(matrix), expm(matrix), rtol=2e-12, atol=1e-14,
    )


@pytest.mark.parametrize("states, moment", list(product((2, 3, 4), (False, True))))
def test_derivative_blocks(states, moment):
    rng = np.random.default_rng(7)
    matrix = rng.uniform(0., .2, (states, states))
    np.fill_diagonal(matrix, 0.)
    matrix -= np.diag(matrix.sum(axis=1) + .1)
    direction = rng.uniform(0., 1., (states, states))
    n = 3 if moment else 2
    block = np.zeros((n * states, n * states))

    for i in range(n):
        block[i*states:(i+1)*states, i*states:(i+1)*states] = matrix.T

    if moment:
        block[:states, states:2*states] = np.eye(states)

    block[-2*states:-states, -states:] = direction
    np.testing.assert_allclose(
        small_expm(block), expm(block), rtol=2e-12, atol=1e-14,
    )


@pytest.mark.parametrize("states", (2, 3, 4))
def test_step_agreement(states):
    rng = np.random.default_rng(7)
    coarse = rng.uniform(0., 1., (8, 2, states, states))
    fine = np.repeat(np.eye(states)[None, None], 32, axis=0).reshape(16, 2, states, states)
    fine[::2] = coarse
    fine[3, 1, 0, 0] += .01
    whole = coarse[:, 0] @ coarse[:, 1]
    halves = fine[:, 0] @ fine[:, 1]
    refined = halves[::2] @ halves[1::2]
    expected = (
        np.max(np.abs(whole - refined), axis=(1, 2))
        <= 1e-8 * np.max(np.abs(refined), axis=(1, 2))
    )
    np.testing.assert_array_equal(_step_agreement(coarse, fine), expected)


@pytest.mark.parametrize("profile", (False, True))
@pytest.mark.parametrize("scale", (0., .1, 5., 100.))
def test_sparse_compensator(profile, scale):
    rng = np.random.default_rng(7)
    n = 100
    dimensions = np.arange(n) % 3
    hours = rng.uniform(.1, 3., n)
    values = csr_matrix(rng.uniform(0., 1., (n, 8)))
    slopes = csr_matrix(rng.uniform(-1., 1., (n, 8)))
    params = rng.uniform(-scale, scale, 8)
    totals = np.array([2, 5, 0])
    log_rates = None if profile else np.array([-2., -1., -np.inf])
    result = integrate_design(
        params,
        hours,
        np.log(hours),
        dimensions,
        totals,
        log_rates,
        values.data,
        values.indices,
        values.indptr,
        slopes.data,
        slopes.indices,
        slopes.indptr,
    )
    change = (slopes @ params) * hours
    weights = np.log(hours) + values @ params + np.maximum(change, 0.) + np.log(exprel(-np.abs(change)))
    peak = np.full(3, -np.inf)
    np.maximum.at(peak, dimensions, weights)
    weights = np.exp(weights - peak[dimensions])
    sums = np.bincount(dimensions, weights=weights, minlength=3)
    log_totals = peak + np.log(sums)
    counts = totals if profile else np.exp(log_totals + log_rates)
    expected = weights * (counts / sums)[dimensions]
    # Stable first moment of the exponential tilt, including large negative slopes.
    fraction = hyp1f1(2., 3., change) / (2 * exprel(change))
    gradient = values.T @ expected + slopes.T @ (expected * hours * fraction)

    for actual, reference in zip(result, (log_totals, gradient, counts)):
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-10)


def test_exposure_rates_preserve_small_active_rates():
    rates = np.array([1e20, 1., .3])
    offsets = np.array([0, 2, 3, 5, 6, 7])
    dimensions = np.array([0, 1, 0, 1, 2, 2, 1])
    updates = np.array([1, 1, -1, -1, 1, -1, 1])
    np.testing.assert_array_equal(
        exposure_rates(rates, offsets, dimensions, updates),
        [1e20, 1., .3, 0.],
    )


@pytest.mark.parametrize("cross, batch_kind", list(product((False, True), (0, 1, 2))))
def test_compiled_path_aggregation(cross, batch_kind):
    boundaries = np.linspace(0., 12., 25)
    edges = np.arange(2., 13.)
    baseline = np.full((len(boundaries), 3), .1)
    alpha = np.full((3, 3), .05) if cross else np.full(3, .1)
    args = (
        boundaries, baseline, 0., np.array([[-.2, .2], [.1, -.1]]),
        np.array([1/3, 1.]), np.array([1., 2.]), alpha, .5, np.zeros(3),
        np.array([1, 2]), np.tile([.6, 1.], (3, 1)), 2.,
    )
    extra = (100_000, batch_kind, np.full(3, .65), np.linspace(-.01, .01, 24))
    n = 20
    actual = simulate_paths(*args, np.random.default_rng(7), *extra, edges, n)
    rng = np.random.default_rng(7)
    counts = np.zeros(n, dtype=np.int64)
    hourly = np.zeros((n, len(edges) - 1), dtype=np.int64)
    first = np.full(n, np.inf)
    states = np.zeros((2, 3))

    for i in range(n):
        path = simulate_arrivals(*args, rng, *extra)
        counts[i] = path.sizes.sum()
        bins = np.searchsorted(edges, path.times, side="right") - 1
        np.add.at(hourly[i], bins, path.sizes)

        if len(path.times):
            first[i] = path.times[0]
            states[path.states[0], path.dimensions[0]] += 1

    for observed, expected in zip(actual, (counts, hourly, first, states)):
        np.testing.assert_array_equal(observed, expected)
