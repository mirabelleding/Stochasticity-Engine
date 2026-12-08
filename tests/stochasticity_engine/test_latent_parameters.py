from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from stochasticity_engine.core.parameters import parameter_blocks
from stochasticity_engine.inference import latent
from stochasticity_engine.inference.branching import mean_batch_sizes
from stochasticity_engine.inference.latent_parameters import prepare_latent_parameters


def test_parameter_blocks():
    assert parameter_blocks(2, 0, 3, 1) == (
        slice(0, 2), slice(2, 2), slice(2, 5), slice(5, 6),
    )
    assert parameter_blocks() == ()


def test_mean_batch_sizes():
    np.testing.assert_allclose(
        mean_batch_sizes(np.array([0, 0, 0, 1]), np.array([2, 1, 0])),
        [1.5, 1., 1.],
    )


@pytest.mark.parametrize(
    ("modulate_marks", "cross_excitation"),
    tuple(product((False, True), repeat=2)),
)
def test_latent_parameter_layout(modulate_marks, cross_excitation):
    dimensions = np.array([0, 0, 0, 1])
    totals = np.array([2, 1, 0])
    exposure = np.array([4., 2., 3.])
    codes = np.array([0, 1, 1, 0])

    unpack, penalty, bounds, constraints, initialize = prepare_latent_parameters(
        dimensions, totals, exposure, 3, 31,
        modulate_baseline=True,
        modulate_marks=modulate_marks,
        calendar=True,
        mark_codes=(codes,),
        n_categories=(2,),
        excitation=True,
        cross_excitation=cross_excitation,
        regularization=2.,
        mark_regularization=1.,
    )

    vector = initialize(4., 24., .5)
    rates, params, q, multipliers, marks, alpha, beta = unpack(vector)
    n_marks = 6 if modulate_marks else 0
    n_excitation = 4 if cross_excitation else 2

    assert len(vector) == len(bounds) == 2 + 31 + 2 + 6 + n_marks + n_excitation + 1
    np.testing.assert_allclose(rates, [3 / 14, 3 / 14, 0.])
    np.testing.assert_array_equal(params, np.zeros(31))
    np.testing.assert_allclose(multipliers, [1., 2., 4.])
    np.testing.assert_allclose(q.sum(axis=1), 0.)
    np.testing.assert_allclose(np.diag(q), -1 / 24)
    np.testing.assert_allclose(np.exp(marks[0][:, :2]).sum(axis=-1), 1.)
    assert np.isneginf(marks[0][:, 2]).all()
    assert beta == pytest.approx(.5)
    assert alpha.shape == ((3, 3) if cross_excitation else (3,))
    assert alpha[2].sum() == 0.
    if cross_excitation:
        assert alpha[:, 2].sum() == 0.
        assert constraints[0]["fun"](vector) > 0.
    else:
        assert not constraints

    expected = .08 if modulate_marks else 0.
    assert penalty(vector) == pytest.approx(expected)
    vector[2] = 1.
    assert penalty(vector) == pytest.approx(expected + 1.)


def test_excitation_timeline_prepared_once(monkeypatch):
    origin = np.datetime64("2024-01-01T00", "h")
    timestamps = origin + np.array([1, 2, 3, 8, 9]).astype("timedelta64[h]")
    starts = np.array([origin])
    ends = starts + np.timedelta64(10, "h")
    dimensions = np.zeros(len(timestamps), dtype=np.int64)
    interval_dimensions = np.zeros(1, dtype=np.int64)
    original = latent.prepare_excitation
    calls = []

    def prepare(*args):
        calls.append(None)
        return original(*args)

    monkeypatch.setattr(latent, "prepare_excitation", prepare)
    result = latent.fit_latent(
        timestamps, dimensions, starts, ends, interval_dimensions, 1,
        excitation=True,
    )
    assert result.optimization.success
    assert result.terminal_excitation is not None
    assert len(calls) == 1
