from __future__ import annotations

import numpy as np
from stochasticity_engine.evaluation.acquisition import (
    categorical_kernel,
    next_candidate,
    upper_confidence_bound,
)


def test_categorical_kernel():
    encoded = np.array([[0, 0], [0, 1], [2, 1]])
    covariance = categorical_kernel(encoded, encoded)
    np.testing.assert_allclose(covariance, [
        [1., .5, .25], [.5, 1., .5], [.25, .5, 1.],
    ])
    assert (np.linalg.eigvalsh(covariance) > 0).all()


def test_acquisition():
    encoded = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    values = np.array([0., 10.])
    acquisition = upper_confidence_bound(encoded[:2], values, encoded[2:])
    assert acquisition[1] > acquisition[0]
    assert next_candidate(
        encoded, [2, 3], [0, 1], values.tolist(),
        np.random.default_rng(7),
        initial_points=2,
    ) == 3


def test_acquisition_ignores_nonfinite_observations():
    encoded = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    chosen = next_candidate(
        encoded, [2, 3], [0, 1], [-np.inf, 0.],
        np.random.default_rng(7),
        initial_points=2,
    )
    assert chosen in (2, 3)
