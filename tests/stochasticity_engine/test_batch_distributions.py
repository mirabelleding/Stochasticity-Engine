from itertools import product

import numpy as np
import pytest
from scipy.stats import geom, poisson
from stochasticity_engine.evaluation.likelihood import History, evaluate_history
from stochasticity_engine.evaluation.metrics import parameter_count
from stochasticity_engine.forecast.prediction import predict_process, prepare_future
from stochasticity_engine.inference.branching import BRANCHING_LIMIT, spectral_radius
from stochasticity_engine.inference.process import fit_process
from stochasticity_engine.mechanisms.batch import fit_batch_sizes
from stochasticity_engine.specifications import (
    BatchArrival,
    ExponentialKernel,
    MarkovChain,
)

ORIGIN = np.datetime64("2026-01-05T00:00", "us")
DISTRIBUTIONS = (
    BatchArrival(support=range(1, 5), smoothing=.5),
    BatchArrival(distribution="geometric"),
    BatchArrival(distribution="shifted_poisson"),
)


def history(events, start, end):
    return History(
        ORIGIN + np.asarray(events, dtype="timedelta64[h]"),
        np.zeros(len(events), dtype=np.int64),
        np.array([ORIGIN + np.timedelta64(start, "h")]),
        np.array([ORIGIN + np.timedelta64(end, "h")]),
        np.array([0]), {},
    )


def test_empirical_smoothing():
    sizes, dimensions = np.array([1, 1, 3]), np.array([0, 0, 1])
    batch = fit_batch_sizes(sizes, dimensions, 2, specification=DISTRIBUTIONS[0])
    np.testing.assert_array_equal(batch.sizes, [1, 2, 3, 4])
    np.testing.assert_allclose(batch.probabilities, [[2.5/4, .5/4, .5/4, .5/4], [.5/3, .5/3, 1.5/3, .5/3]])
    np.testing.assert_allclose(batch.mean_sizes, batch.probabilities @ batch.sizes)
    assert np.isfinite(batch.log_probabilities(np.array([4, 2]), np.array([0, 1]))).all()
    assert np.isneginf(batch.log_probabilities(np.array([5]), np.array([0]))).all()
    assert batch.log_likelihood == pytest.approx(batch.log_probabilities(sizes, dimensions).sum())


@pytest.mark.parametrize("distribution,reference,expected", [
    ("geometric", geom, np.array([2.5/3, 1.5/4])),
    ("shifted_poisson", poisson, np.array([.5/2.5, 2.5/1.5])),
])
def test_parametric_batch_fit(distribution, reference, expected):
    sizes, dimensions = np.array([1, 1, 3]), np.array([0, 0, 1])
    batch = fit_batch_sizes(sizes, dimensions, 2, specification=BatchArrival(distribution=distribution))
    np.testing.assert_allclose(batch.parameter, expected)
    shift = int(distribution == "shifted_poisson")
    np.testing.assert_allclose(batch.log_probabilities(sizes, dimensions), reference.logpmf(sizes - shift, expected[dimensions]))
    np.testing.assert_allclose(batch.mean_sizes, reference.mean(expected) + shift)
    assert np.isfinite(batch.log_probabilities(np.array([100, 100]), np.array([0, 1]))).all()
    assert batch.log_likelihood == pytest.approx(batch.log_probabilities(sizes, dimensions).sum())
    assert (batch.probabilities.sum(axis=1) < 1).all()


@pytest.mark.parametrize("distribution", ("geometric", "shifted_poisson"))
def test_unregularized_singletons(distribution):
    batch = fit_batch_sizes(
        np.ones(3, dtype=int), np.zeros(3, dtype=int), 1,
        specification=BatchArrival(distribution=distribution, smoothing=0.),
    )
    np.testing.assert_allclose(batch.mean_sizes, 1.)
    assert batch.log_likelihood == 0.
    assert np.isneginf(batch.log_probabilities(np.array([2]), np.array([0]))).all()


@pytest.mark.parametrize("options", (
    {"distribution": "unknown"}, {"support": []}, {"support": [1, 1]},
    {"support": [0, 1]}, {"support": [True, 2]}, {"support": [1.5, 2]},
    {"distribution": "geometric", "support": [1, 2]},
    {"smoothing": -1.}, {"smoothing": np.inf}, {"smoothing": np.nan},
))
def test_invalid_batch_specification(options):
    with pytest.raises(ValueError):
        BatchArrival(**options)


def test_empirical_observation_outside_support():
    with pytest.raises(ValueError, match="outside"):
        fit_batch_sizes(np.array([3]), np.array([0]), 1, specification=BatchArrival(support=[1, 2]))


@pytest.mark.parametrize("specification", DISTRIBUTIONS)
def test_unseen_batch_evaluation_and_forecast(specification):
    training = history([1, 2], 0, 4)
    test = history([5, 5, 5], 4, 8)
    fitted = fit_process(*training[:5], (None,), {}, batch=specification)
    score = evaluate_history(fitted, training, test)
    assert score.n_arrivals == 1
    assert score.n_occurrences == 3
    assert np.isfinite(score.log_likelihood)
    assert score.batch_log_likelihood == pytest.approx(fitted.batch.log_probabilities(np.array([3]), np.array([0])).item())
    expected_count = 1 + (3 if specification.distribution == "empirical" else 1)
    assert parameter_count(fitted) == expected_count

    forecast = predict_process(fitted, training.ends[0], test.ends[0], n_simulations=20_000, seed=7)
    mean = fitted.batch.mean_sizes.item()
    np.testing.assert_allclose(forecast.intensity, .5 * mean)
    assert float((forecast.pmf * forecast.pmf["count"]).sum()) == pytest.approx(2 * mean, rel=.04)
    assert float(forecast.cdf[-1]) == pytest.approx(1 - np.exp(-2), abs=.015)
    assert float(forecast.pmf.sel(count=0)) == pytest.approx(np.exp(-2), abs=.015)
    assert float(forecast.pmf.sum()) == pytest.approx(1.)


@pytest.mark.parametrize("distribution", ("geometric", "shifted_poisson"))
def test_unbounded_batch_sampling(distribution):
    from stochasticity_engine.forecast.simulation import simulate_arrivals

    training = history([1], 0, 2)
    fitted = fit_process(*training[:5], (None,), {}, batch=BatchArrival(distribution=distribution))
    future = prepare_future(fitted, training.ends[0], training.ends[0] + np.timedelta64(2000, "h"))
    path = simulate_arrivals(
        future.boundaries, future.baseline, future.slope, future.q,
        future.initial_cdf, future.multipliers, future.alpha, future.beta,
        future.terminal, future.support, future.batch_cdf, 0.,
        np.random.default_rng(7), 100_000, future.batch_kind, future.batch_parameter,
    )
    assert path.sizes.max() > fitted.batch.sizes.max()
    assert path.sizes.mean() == pytest.approx(fitted.batch.mean_sizes.item(), rel=.06)


@pytest.mark.parametrize(("cross", "latent"), tuple(product((False, True), repeat=2)))
def test_fitted_batch_mean_in_stability(cross, latent):
    # A wide, explicitly declared empirical support makes the fitted mean
    # substantially larger than the historical mean of singleton arrivals.
    training = history([1, 2, 3, 20, 21, 22, 40, 41, 42], 0, 60)
    fitted = fit_process(
        *training[:5], (None,), {},
        batch=BatchArrival(support=range(1, 21), smoothing=1.),
        excitation=ExponentialKernel(cross_excitation=cross),
        latent=MarkovChain() if latent else None,
    )
    temporal = fitted.temporal
    branching = temporal.alpha / temporal.beta * fitted.batch.mean_sizes
    radius = spectral_radius(branching) if cross else branching.max()
    assert radius <= BRANCHING_LIMIT + 1e-6


def test_optimizer_compares_batch_distributions():
    import polars as pl
    from stochasticity_engine import ModelOptimizer, TemporalPointProcess

    training = history([1, 2, 5, 5, 5], 0, 8)
    occurrences = pl.DataFrame({"time": training.timestamps})
    exposure = pl.DataFrame({"start": training.starts, "end": training.ends})
    optimizer = ModelOptimizer(
        occurrences, exposure, timestamp="time",
        search_space={"batch": list(DISTRIBUTIONS)},
        cutoff=str(ORIGIN + np.timedelta64(4, "h")),
        objective="out_of_sample_log_likelihood",
    ).run()
    assert optimizer.results.height == 3
    assert optimizer.results["out_of_sample_log_likelihood"].is_finite().all()
    assert optimizer.results["batch_support"].dtype == pl.List(pl.Int64)
    assert optimizer.results["batch_smoothing"].to_list() == [.5] * 3

    model = TemporalPointProcess(
        occurrences, exposure, timestamp="time",
        batch=BatchArrival(distribution="geometric"),
    ).fit()
    summary = model.summary()
    probabilities = summary.sections["Batch Distribution"]["probability"]
    assert "Other sizes" in summary.sections["Batch Distribution"]["batch_size"]
    assert probabilities[-1] > 0.
    assert probabilities.sum() == pytest.approx(1.)
    assert "Batch Parameters" in summary.tables
