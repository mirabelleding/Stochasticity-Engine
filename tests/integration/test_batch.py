from __future__ import annotations

from itertools import product

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import ModelOptimizer, TemporalPointProcess
from stochasticity_engine.core.specifications import (
    BatchArrival,
    ExponentialKernel,
    MarkovChain,
)
from stochasticity_engine.evaluation.likelihood import History, evaluate_history
from stochasticity_engine.evaluation.metrics import parameter_count
from stochasticity_engine.forecast.prediction import predict_process
from stochasticity_engine.inference.deterministic import fit_deterministic
from stochasticity_engine.inference.fit import MarkData, fit_process
from stochasticity_engine.inference.hawkes import (
    HawkesFit,
    fit_hawkes,
    prepare_hawkes,
)
from stochasticity_engine.mechanisms.batch import (
    fit_batch_sizes,
    prepare_batches,
)
from stochasticity_engine.mechanisms.computation import spectral_radius
from stochasticity_engine.mechanisms.excitation import (
    BRANCHING_LIMIT,
    excitation_terms,
    prepare_excitation,
)

DISTRIBUTION_ORIGIN = np.datetime64("2026-01-05T00:00", "us")
DISTRIBUTIONS = (
    BatchArrival(support=range(1, 5), smoothing=.5),
    BatchArrival(distribution="geometric"),
    BatchArrival(distribution="shifted_poisson"),
)


def history(events, start, end):
    return History(
        DISTRIBUTION_ORIGIN + np.asarray(events, dtype="timedelta64[h]"),
        np.zeros(len(events), dtype=np.int64),
        np.array([DISTRIBUTION_ORIGIN + np.timedelta64(start, "h")]),
        np.array([DISTRIBUTION_ORIGIN + np.timedelta64(end, "h")]),
        np.array([0]), {},
    )


@pytest.mark.intensive
@pytest.mark.parametrize("specification", DISTRIBUTIONS)
def test_unseen_batch_evaluation_and_forecast(specification):
    training = history([1, 2], 0, 4)
    test = history([5, 5, 5], 4, 8)
    fitted = fit_process(
        *training[:5], (None,), {},
        batch=specification,
    )
    score = evaluate_history(fitted, training, test)
    assert score.n_arrivals == 1
    assert score.n_occurrences == 3
    assert np.isfinite(score.log_likelihood)
    assert score.batch_log_likelihood == pytest.approx(
        fitted.batch.log_probabilities(np.array([3]), np.array([0])).item(),
    )
    expected_count = 1 + (
        3 if specification.distribution == "empirical"
        else 1
    )
    assert parameter_count(fitted) == expected_count

    forecast = predict_process(
        fitted,
        training.ends[0],
        test.ends[0],
        n_simulations=20_000,
        seed=7,
    )
    mean = fitted.batch.mean_sizes.item()
    np.testing.assert_allclose(forecast.intensity, .5 * mean)
    assert float(
        (forecast.pmf * forecast.pmf["count"]).sum(),
    ) == pytest.approx(
        2 * mean,
        rel=.04,
    )
    assert float(forecast.cdf[-1]) == pytest.approx(
        1 - np.exp(-2),
        abs=.015,
    )
    assert float(
        forecast.pmf.sel(count=0),
    ) == pytest.approx(
        np.exp(-2),
        abs=.015,
    )
    assert float(forecast.pmf.sum()) == pytest.approx(1.)


@pytest.mark.intensive
@pytest.mark.parametrize(
    ("cross", "latent"),
    tuple(product((False, True), repeat=2)),
)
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
    branching = (
        temporal.alpha / temporal.beta
        * fitted.batch.mean_sizes
    )
    radius = spectral_radius(branching) if cross else branching.max()
    assert radius <= BRANCHING_LIMIT + 1e-6


def test_optimizer_compares_batch_distributions(mocked_trials):

    training = history([1, 2, 5, 5, 5], 0, 8)
    occurrences = pl.DataFrame({"time": training.timestamps})
    exposure = pl.DataFrame({
        "start": training.starts,
        "end": training.ends,
    })
    optimizer = ModelOptimizer(
        occurrences, exposure,
        timestamp="time",
        search_space={"batch": list(DISTRIBUTIONS)},
        cutoff=str(DISTRIBUTION_ORIGIN + np.timedelta64(4, "h")),
        objective="out_of_sample_log_likelihood",
        trial_timeout=None,
    ).run()
    assert optimizer.results.height == 3
    assert (
        optimizer.results["out_of_sample_log_likelihood"]
        .is_finite()
        .all()
    )
    assert optimizer.results["batch_support"].dtype == pl.List(pl.Int64)
    assert optimizer.results["batch_smoothing"].to_list() == [.5] * 3

    model = TemporalPointProcess(
        occurrences, exposure,
        timestamp="time",
        batch=BatchArrival(distribution="geometric"),
    ).fit()
    summary = model.summary()
    probabilities = summary.sections["Batch Distribution"]["probability"]
    assert (
        "Other sizes"
        in summary.sections["Batch Distribution"]["batch_size"]
    )
    assert probabilities[-1] > 0.
    assert probabilities.sum() == pytest.approx(1.)
    assert "Batch Parameters" in summary.tables


BATCH_ORIGIN = np.datetime64("2026-01-05T00:00", "h")


@pytest.fixture
def batch_data():
    times = BATCH_ORIGIN + np.array(
        [5, 1, 1, 3, 1, 5, 6, 5, 2, 2],
        dtype="timedelta64[h]",
    )
    dims = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1])
    starts = BATCH_ORIGIN + np.array(
        [0, 0, 0],
        dtype="timedelta64[h]",
    )
    ends = BATCH_ORIGIN + np.array(
        [8, 8, 8],
        dtype="timedelta64[h]",
    )

    return times, dims, starts, ends, np.arange(3), 3


def test_poisson_batches(batch_data):
    times, dims, *exposure = batch_data
    mask, sizes = prepare_batches(times, dims)
    fitted = fit_deterministic(times[mask], dims[mask], *exposure)
    np.testing.assert_allclose(fitted.rates, [3/8, 4/8, 0])
    batch = fit_batch_sizes(sizes, dims[mask], 3)
    expected = (
        np.log(3 / 8) * 3
        + np.log(4 / 8) * 4
        - 7
        + batch.log_likelihood
    )
    assert (
        fitted.log_likelihood + batch.log_likelihood
        == pytest.approx(expected)
    )


@pytest.mark.intensive
@pytest.mark.parametrize("cross", (False, True))
def test_batch_likelihood(batch_data, cross):
    times, dims, *exposure = batch_data
    mask, _ = prepare_batches(times, dims)
    fitted = fit_hawkes(
        *batch_data,
        cross_excitation=cross,
        arrival_mask=mask,
    )
    events, integrated, terminal = excitation_terms(
        *prepare_excitation(*batch_data[:-1]),
        fitted.alpha, fitted.beta,
    )
    expected = (
        np.log(fitted.rates[dims[mask]] + events[mask]).sum()
        - 8 * fitted.rates.sum()
        - integrated.sum()
    )
    assert fitted.log_likelihood == pytest.approx(expected)
    np.testing.assert_allclose(fitted.terminal_excitation, terminal)
    assert (
        fitted.log_likelihood >= fit_deterministic(
            times[mask], dims[mask], *exposure,
        ).log_likelihood - 1e-6
    )
    mean_sizes = np.array([5 / 3, 5 / 4, 1])
    branching = fitted.alpha / fitted.beta * mean_sizes
    radius = (
        np.max(np.abs(np.linalg.eigvals(branching)))
        if cross
        else branching.max()
    )
    assert radius < 1


def test_batch_excitation_keeps_multiplicity(batch_data):
    times, dims, *_ = batch_data
    mask, _ = prepare_batches(times, dims)
    evaluate, log_scale, _, _, _, timeline = prepare_hawkes(
        *batch_data,
        arrival_mask=mask,
    )
    beta = 0.5
    branching = np.array([0.3, 0.2, 0.])
    vector = np.r_[np.zeros(3), branching, np.log(beta)]
    loss, _ = evaluate(vector)
    events, integrated, _ = excitation_terms(
        *timeline, beta * branching, beta,
    )
    expected = (
        8 * np.exp(log_scale).sum()
        + integrated.sum()
        - np.log(np.exp(log_scale[dims[mask]]) + events[mask]).sum()
    )
    assert loss == pytest.approx(expected)
    # At hour 3, dimension 0 has two preceding occurrences at hour 1.
    assert events[3] == pytest.approx(
        2 * beta * branching[0] * np.exp(-2 * beta),
    )


@pytest.mark.intensive
@pytest.mark.parametrize("cross", (False, True))
def test_large_batch_stability(cross):
    times = BATCH_ORIGIN + np.repeat(np.arange(1, 9), 8).astype(
        "timedelta64[h]",
    )
    dims = np.zeros(times.size, dtype=int)
    mask, _ = prepare_batches(times, dims)
    fitted = fit_hawkes(
        times,
        dims,
        np.array([BATCH_ORIGIN]),
        np.array(
            [BATCH_ORIGIN + np.timedelta64(10, "h")],
        ),
        np.array([0]), 1,
        cross_excitation=cross,
        arrival_mask=mask,
    )
    assert 8 * fitted.alpha.item() / fitted.beta < 1


PROCESS_ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def timestamps(hours):
    return PROCESS_ORIGIN + np.rint(np.asarray(hours) * 60).astype(
        "timedelta64[m]",
    )


@pytest.fixture
def process_data():
    times = timestamps([5, 1, 1, 3, 1, 5, 6, 5, 2, 2])
    dims = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1])
    marks = {
        "severity": MarkData(
            ("low", "high", "unused"),
            np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1]),
        ),
    }

    return (
        times, dims,
        timestamps([0, 0, 0]), timestamps([8, 8, 8]),
        np.arange(3), ("A", "B", "C"), marks,
    )


@pytest.mark.intensive
@pytest.mark.parametrize("cross", (
    True,
))
def test_hawkes_batch_fit_replay(process_data, cross):
    times, dims, starts, ends, ed, _, _ = process_data
    result = fit_process(
        *process_data,
        excitation=ExponentialKernel(cross),
        batch=BatchArrival(),
    )
    fitted = result.temporal
    mask, _ = prepare_batches(times, dims)
    assert isinstance(fitted, HawkesFit)
    np.testing.assert_allclose(
        result.batch.mean_sizes,
        [5 / 3, 5 / 4, 1.],
    )
    event, integral, terminal = excitation_terms(
        *prepare_excitation(
            times, dims, starts,
            ends, ed,
        ),
        fitted.alpha,
        fitted.beta,
    )
    expected = (
        np.log(fitted.rates[dims[mask]] + event[mask]).sum()
        - 8 * fitted.rates.sum() - integral.sum()
    )
    assert result.temporal_log_likelihood == pytest.approx(expected)
    np.testing.assert_allclose(fitted.terminal_excitation, terminal)
