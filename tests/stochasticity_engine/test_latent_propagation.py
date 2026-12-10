from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

from stochasticity_engine.mechanisms.latent_gradient import _propagators, filter_gradient
from stochasticity_engine.mechanisms.latent_state import (
    filter_states,
    generator,
    stationary_distribution,
)


@pytest.mark.parametrize("states", (2, 3, 4))
@pytest.mark.parametrize("slopes", [
    [0., 0., 0., 0., 0.],
    [0., .12, 0., -.1, 0.],
    [.08, .12, -.06, -.1, .03],
])
def test_interval_gradient(states, slopes):
    rng = np.random.default_rng(7)
    q = generator(rng.uniform(.02, .3, (states, states)) * (1 - np.eye(states)))
    durations = np.array([.5, 2., 1., 3., 2.])
    hazards = rng.uniform(.1, .5, (len(durations), states))
    hazards[2] = 0.
    hazards[4] = .2
    slopes = np.asarray(slopes)
    emissions = rng.normal(0., .3, (len(durations) + 1, states))
    result = filter_gradient(
        q,
        durations,
        hazards,
        emissions,
        slope=slopes,
        trend=True,
    )

    def likelihood(generator, rates, trend):
        return filter_states(
            generator,
            stationary_distribution(generator),
            durations,
            rates,
            emissions,
            slope=trend,
        )[0]

    assert result.log_likelihood == pytest.approx(
        likelihood(q, hazards, slopes), abs=1e-7,
    )
    np.testing.assert_allclose(result.emissions.sum(axis=1), 1., atol=1e-10)
    step = 1e-5

    for i in range(len(slopes)):
        delta = step * np.eye(len(slopes))[i]
        numerical = (
            likelihood(q, hazards, slopes + delta)
            - likelihood(q, hazards, slopes - delta)
        ) / (2 * step)
        assert result.slope[i] == pytest.approx(numerical, abs=2e-5, rel=2e-5)

    for i, j in product(range(len(hazards)), range(states)):
        delta = np.zeros_like(hazards)
        delta[i, j] = step
        numerical = (
            likelihood(q, hazards + delta, slopes)
            - likelihood(q, hazards - delta, slopes)
        ) / (2 * step)
        assert result.hazards[i, j] == pytest.approx(numerical, abs=2e-5, rel=2e-5)

    for i, j in product(range(states), repeat=2):
        if i == j:
            continue

        delta = np.zeros_like(q)
        delta[i, j], delta[i, i] = step, -step
        numerical = (
            likelihood(q + delta, hazards, slopes)
            - likelihood(q - delta, hazards, slopes)
        ) / (2 * step)
        analytical = result.generator[i, j] - result.generator[i, i]
        assert analytical == pytest.approx(numerical, abs=2e-5, rel=2e-5)


def test_constant_intervals_use_single_exact_step():
    q = generator(np.array([[0., .1], [.2, 0.]]))
    durations = np.ones(5)
    relative = np.array([[0., .3], [0., .3], [0., 0.], [0., .3], [0., .3]])
    slopes = np.array([0., .1, 0., -.1, 0.])
    rows, _, transitions, _, _, _ = _propagators(
        q, relative, durations, slopes, True,
    )
    assert np.all(np.diff(rows) >= 0)

    for i in (0, 2, 4):
        assert np.count_nonzero(rows == i) == 1
        np.testing.assert_allclose(
            transitions[rows == i][0],
            expm(q - np.diag(relative[i])),
            atol=1e-14,
        )

    np.testing.assert_array_equal(transitions[rows == 0], transitions[rows == 4])
