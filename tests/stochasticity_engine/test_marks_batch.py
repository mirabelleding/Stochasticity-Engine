from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.optimize import check_grad
from stochasticity_engine.inference.deterministic import fit_deterministic
from stochasticity_engine.inference.hawkes import fit_hawkes, prepare_hawkes
from stochasticity_engine.mechanisms.batch import fit_batch_sizes, prepare_batches
from stochasticity_engine.mechanisms.excitation import (
    excitation_terms,
    prepare_excitation,
)
from stochasticity_engine.mechanisms.marks import fit_categorical, fit_marks

ORIGIN = np.datetime64("2026-01-05T00:00", "h")


@pytest.fixture
def data():
    times = ORIGIN + np.array([5, 1, 1, 3, 1, 5, 6, 5, 2, 2], dtype="timedelta64[h]")
    dims = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1])
    starts = ORIGIN + np.array([0, 0, 0], dtype="timedelta64[h]")
    ends = ORIGIN + np.array([8, 8, 8], dtype="timedelta64[h]")
    return times, dims, starts, ends, np.arange(3), 3


def test_categorical():
    probabilities, ll = fit_categorical(
        np.array([0, 0, 2, 1, 1]), np.array([0, 0, 0, 1, 1]), 3, 4,
    )
    np.testing.assert_allclose(probabilities, [[2/3, 0, 1/3, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
    assert ll == pytest.approx(2 * np.log(2/3) + np.log(1/3))


def test_marks_preserve_enum_order():
    pl = pytest.importorskip("polars")
    from stochasticity_engine.core.inputs import Inputs

    inputs = Inputs(pl.DataFrame({
        "time": ["2026-01-05 00:00", "2026-01-05 01:00", "2026-01-05 02:00"],
        "severity": pl.Series(["high", "low", "high"], dtype=pl.Enum(["low", "high", "unused"])),
        "kind": ["a", "b", "b"],
    }), timestamp="time", marks=("severity", "kind"))
    fitted = fit_marks(inputs, np.zeros(3, dtype=np.int64), 1)
    assert fitted["severity"].categories == ("low", "high", "unused")
    np.testing.assert_allclose(fitted["severity"].probabilities, [[1/3, 2/3, 0]])
    assert fitted["kind"].categories == ("a", "b")
    assert sum(m.log_likelihood for m in fitted.values()) == pytest.approx(2 * (np.log(1/3) + 2*np.log(2/3)))


def test_batches(data):
    times, dims, *_ = data
    mask, sizes = prepare_batches(times, dims)
    np.testing.assert_array_equal(mask, [True, True, True, True, False, True, True, False, True, False])
    np.testing.assert_array_equal(sizes, [2, 1, 2, 1, 1, 1, 2])
    assert sizes.sum() == len(times)
    fitted = fit_batch_sizes(sizes, dims[mask], 3)
    np.testing.assert_array_equal(fitted.sizes, [1, 2])
    np.testing.assert_allclose(fitted.probabilities, [[1/3, 2/3], [3/4, 1/4], [0, 0]])
    assert fitted.log_likelihood == pytest.approx(np.log(1/3) + 2*np.log(2/3) + 3*np.log(3/4) + np.log(1/4))


def test_nanosecond_batches():
    times = np.datetime64("2026-01-05", "ns") + np.array([1, 2, 1, 1], dtype="timedelta64[ns]")
    mask, sizes = prepare_batches(times, np.array([0, 0, 1, 0]))
    np.testing.assert_array_equal(mask, [True, True, True, False])
    np.testing.assert_array_equal(sizes, [2, 1, 1])


def test_single_arrivals():
    mask, sizes = prepare_batches(ORIGIN + np.arange(4).astype("timedelta64[h]"), np.zeros(4, dtype=int))
    assert mask.all()
    fitted = fit_batch_sizes(sizes, np.zeros(4, dtype=int), 1)
    np.testing.assert_array_equal(fitted.sizes, [1])
    np.testing.assert_array_equal(fitted.probabilities, [[1]])
    assert fitted.log_likelihood == 0


def test_sparse_batch_support():
    fitted = fit_batch_sizes(np.array([1, 1000000, 1]), np.zeros(3, dtype=int), 1)
    np.testing.assert_array_equal(fitted.sizes, [1, 1000000])
    np.testing.assert_allclose(fitted.probabilities, [[2/3, 1/3]])


def test_poisson_batches(data):
    times, dims, *exposure = data
    mask, sizes = prepare_batches(times, dims)
    fitted = fit_deterministic(times[mask], dims[mask], *exposure)
    np.testing.assert_allclose(fitted.rates, [3/8, 4/8, 0])
    batch = fit_batch_sizes(sizes, dims[mask], 3)
    expected = np.log(3/8)*3 + np.log(4/8)*4 - 7 + batch.log_likelihood
    assert fitted.log_likelihood + batch.log_likelihood == pytest.approx(expected)


@pytest.mark.parametrize(("calendar", "trend", "cuts", "cross"), tuple(product((False, True), repeat=4)))
def test_batch_gradient(data, calendar, trend, cuts, cross):
    mask, _ = prepare_batches(*data[:2])
    evaluate, _, params, _, _, _ = prepare_hawkes(
        *data, calendar=calendar, trend=trend,
        changepoints=ORIGIN + np.array([4], dtype="timedelta64[h]") if cuts else None,
        cross_excitation=cross, arrival_mask=mask,
    )
    rng = np.random.default_rng(4)
    vector = np.r_[rng.normal(0, 0.2, 3 + params.size), rng.uniform(0.02, 0.1, 9 if cross else 3), np.log(0.7)]
    assert check_grad(lambda p: evaluate(p)[0], lambda p: evaluate(p)[1], vector) < 2e-5


@pytest.mark.parametrize("cross", (False, True))
def test_batch_likelihood(data, cross):
    times, dims, *exposure = data
    mask, _ = prepare_batches(times, dims)
    fitted = fit_hawkes(*data, cross_excitation=cross, arrival_mask=mask)
    events, integrated, terminal = excitation_terms(
        *prepare_excitation(*data[:-1]), fitted.alpha, fitted.beta,
    )
    expected = np.log(fitted.rates[dims[mask]] + events[mask]).sum() - 8*fitted.rates.sum() - integrated.sum()
    assert fitted.log_likelihood == pytest.approx(expected)
    np.testing.assert_allclose(fitted.terminal_excitation, terminal)
    assert fitted.log_likelihood >= fit_deterministic(times[mask], dims[mask], *exposure).log_likelihood - 1e-6
    mean_sizes = np.array([5/3, 5/4, 1])
    branching = fitted.alpha / fitted.beta * mean_sizes
    radius = np.max(np.abs(np.linalg.eigvals(branching))) if cross else branching.max()
    assert radius < 1


def test_batch_excitation_keeps_multiplicity(data):
    times, dims, *_ = data
    mask, _ = prepare_batches(times, dims)
    evaluate, log_scale, _, _, _, timeline = prepare_hawkes(*data, arrival_mask=mask)
    beta = 0.5
    branching = np.array([0.3, 0.2, 0.])
    vector = np.r_[np.zeros(3), branching, np.log(beta)]
    loss, _ = evaluate(vector)
    events, integrated, _ = excitation_terms(*timeline, beta*branching, beta)
    expected = 8*np.exp(log_scale).sum() + integrated.sum() - np.log(np.exp(log_scale[dims[mask]]) + events[mask]).sum()
    assert loss == pytest.approx(expected)
    # At hour 3, dimension 0 has two preceding occurrences at hour 1.
    assert events[3] == pytest.approx(2 * beta * branching[0] * np.exp(-2*beta))


def test_all_true_mask_equivalence(data):
    a, *_ = prepare_hawkes(*data)
    b, *_ = prepare_hawkes(*data, arrival_mask=np.ones(len(data[0]), dtype=bool))
    vector = np.r_[np.zeros(3), [0.2, 0.3, 0], 0.]
    loss_a, grad_a = a(vector)
    loss_b, grad_b = b(vector)
    assert loss_a == loss_b
    np.testing.assert_array_equal(grad_a, grad_b)


@pytest.mark.parametrize("cross", (False, True))
def test_large_batch_stability(cross):
    times = ORIGIN + np.repeat(np.arange(1, 9), 8).astype("timedelta64[h]")
    dims = np.zeros(times.size, dtype=int)
    mask, _ = prepare_batches(times, dims)
    fitted = fit_hawkes(
        times, dims, np.array([ORIGIN]), np.array([ORIGIN + np.timedelta64(10, "h")]),
        np.array([0]), 1, cross_excitation=cross, arrival_mask=mask,
    )
    assert 8 * fitted.alpha.item() / fitted.beta < 1
