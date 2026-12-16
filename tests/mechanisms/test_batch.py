from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import geom, poisson
from stochasticity_engine.core.specifications import BatchArrival
from stochasticity_engine.mechanisms.batch import (
    fit_batch_sizes,
    mean_batch_sizes,
    prepare_batches,
)


def test_mean_batch_sizes():
    np.testing.assert_allclose(
        mean_batch_sizes(np.array([0, 0, 0, 1]), np.array([2, 1, 0])),
        [1.5, 1., 1.],
    )


DISTRIBUTIONS = (
    BatchArrival(support=range(1, 5), smoothing=.5),
    BatchArrival(distribution="geometric"),
    BatchArrival(distribution="shifted_poisson"),
)


def test_empirical_smoothing():
    sizes, dimensions = np.array([1, 1, 3]), np.array([0, 0, 1])
    batch = fit_batch_sizes(
        sizes, dimensions, 2,
        specification=DISTRIBUTIONS[0],
    )
    np.testing.assert_array_equal(batch.sizes, [1, 2, 3, 4])
    np.testing.assert_allclose(
        batch.probabilities,
        [
            [2.5 / 4, .5 / 4, .5 / 4, .5 / 4],
            [.5 / 3, .5 / 3, 1.5 / 3, .5 / 3],
        ],
    )
    np.testing.assert_allclose(
        batch.mean_sizes,
        batch.probabilities @ batch.sizes,
    )
    assert np.isfinite(
        batch.log_probabilities(np.array([4, 2]), np.array([0, 1])),
    ).all()
    assert np.isneginf(
        batch.log_probabilities(np.array([5]), np.array([0])),
    ).all()
    assert batch.log_likelihood == pytest.approx(
        batch.log_probabilities(sizes, dimensions).sum(),
    )


@pytest.mark.parametrize("distribution,reference,expected", [
    ("geometric", geom, np.array([2.5/3, 1.5/4])),
    ("shifted_poisson", poisson, np.array([.5/2.5, 2.5/1.5])),
])
def test_parametric_batch_fit(distribution, reference, expected):
    sizes, dimensions = np.array([1, 1, 3]), np.array([0, 0, 1])
    batch = fit_batch_sizes(
        sizes, dimensions, 2,
        specification=BatchArrival(distribution=distribution),
    )
    np.testing.assert_allclose(batch.parameter, expected)
    shift = int(distribution == "shifted_poisson")
    np.testing.assert_allclose(
        batch.log_probabilities(sizes, dimensions),
        reference.logpmf(sizes - shift, expected[dimensions]),
    )
    np.testing.assert_allclose(
        batch.mean_sizes,
        reference.mean(expected) + shift,
    )
    assert np.isfinite(
        batch.log_probabilities(
            np.array([100, 100]),
            np.array([0, 1]),
        ),
    ).all()
    assert batch.log_likelihood == pytest.approx(
        batch.log_probabilities(sizes, dimensions).sum(),
    )
    assert (batch.probabilities.sum(axis=1) < 1).all()


@pytest.mark.parametrize("distribution", ("geometric", "shifted_poisson"))
def test_unregularized_singletons(distribution):
    batch = fit_batch_sizes(
        np.ones(3, dtype=int), np.zeros(3, dtype=int), 1,
        specification=BatchArrival(
            distribution=distribution,
            smoothing=0.,
        ),
    )
    np.testing.assert_allclose(batch.mean_sizes, 1.)
    assert batch.log_likelihood == 0.
    assert np.isneginf(
        batch.log_probabilities(np.array([2]), np.array([0])),
    ).all()


def test_empirical_observation_outside_support():
    with pytest.raises(ValueError, match="outside"):
        fit_batch_sizes(
            np.array([3]),
            np.array([0]),
            1,
            specification=BatchArrival(support=[1, 2]),
        )


ORIGIN = np.datetime64("2026-01-05T00:00", "h")


@pytest.fixture
def data():
    times = ORIGIN + np.array(
        [5, 1, 1, 3, 1, 5, 6, 5, 2, 2],
        dtype="timedelta64[h]",
    )
    dims = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1])
    starts = ORIGIN + np.array([0, 0, 0], dtype="timedelta64[h]")
    ends = ORIGIN + np.array([8, 8, 8], dtype="timedelta64[h]")

    return times, dims, starts, ends, np.arange(3), 3


def test_batches(data):
    times, dims, *_ = data
    mask, sizes = prepare_batches(times, dims)
    np.testing.assert_array_equal(
        mask,
        [True, True, True, True, False, True, True, False, True, False],
    )
    np.testing.assert_array_equal(sizes, [2, 1, 2, 1, 1, 1, 2])
    assert sizes.sum() == len(times)
    fitted = fit_batch_sizes(sizes, dims[mask], 3)
    np.testing.assert_array_equal(fitted.sizes, [1, 2])
    np.testing.assert_allclose(
        fitted.probabilities,
        [
            [1 / 3, 2 / 3],
            [3 / 4, 1 / 4],
            [0, 0],
        ],
    )
    assert fitted.log_likelihood == pytest.approx(
        np.log(1/3) + 2*np.log(2/3) + 3*np.log(3/4) + np.log(1/4),
    )


def test_nanosecond_batches():
    times = np.datetime64(
        "2026-01-05", "ns",
    ) + np.array(
        [1, 2, 1, 1],
        dtype="timedelta64[ns]",
    )
    mask, sizes = prepare_batches(times, np.array([0, 0, 1, 0]))
    np.testing.assert_array_equal(mask, [True, True, True, False])
    np.testing.assert_array_equal(sizes, [2, 1, 1])


def test_single_arrivals():
    mask, sizes = prepare_batches(
        ORIGIN + np.arange(4).astype("timedelta64[h]"),
        np.zeros(4, dtype=int),
    )
    assert mask.all()
    fitted = fit_batch_sizes(sizes, np.zeros(4, dtype=int), 1)
    np.testing.assert_array_equal(fitted.sizes, [1])
    np.testing.assert_array_equal(fitted.probabilities, [[1]])
    assert fitted.log_likelihood == 0


def test_sparse_batch_support():
    fitted = fit_batch_sizes(
        np.array([1, 1000000, 1]),
        np.zeros(3, dtype=int),
        1,
    )
    np.testing.assert_array_equal(fitted.sizes, [1, 1000000])
    np.testing.assert_allclose(fitted.probabilities, [[2/3, 1/3]])
