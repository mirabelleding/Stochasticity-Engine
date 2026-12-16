from __future__ import annotations

from itertools import product
from unittest.mock import Mock

import numpy as np
import pytest
from stochasticity_engine import (
    BatchArrival,
    Calendar,
    ChangePoint,
    ExponentialKernel,
    LinearTrend,
    MarkovChain,
)
from stochasticity_engine.evaluation.likelihood import History, evaluate_history
from stochasticity_engine.inference import fit as fit_module
from stochasticity_engine.inference.deterministic import DeterministicFit
from stochasticity_engine.inference.fit import MarkData, fit_process
from stochasticity_engine.inference.hawkes import HawkesFit
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.mechanisms.batch import prepare_batches

OPTIONS_ORIGIN = np.datetime64("2026-01-05T00:00", "us")


def times(hours):
    return OPTIONS_ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


@pytest.mark.intensive
@pytest.mark.parametrize(
    ("latent", "smoothing"),
    tuple(product((False, True), (0., .5))),
)
def test_process_smoothing(latent, smoothing):
    train = History(
        times([1, 2, 3, 5, 6, 7]), np.zeros(6, dtype=int),
        times([0]), times([8]), np.array([0]),
        {"mark": np.array([0, 0, 0, 1, 1, 1])},
    )

    test = History(
        times([9]), np.array([0]),
        times([8]), times([10]), np.array([0]), {"mark": np.array([2])},
    )

    fitted = fit_process(
        *train[:5],
        (None,),
        {"mark": MarkData(
            ("a", "b", "c"),
            train.marks["mark"],
        )},
        latent=MarkovChain() if latent else None,
        mark_smoothing=smoothing,
    )

    expected = (
        (np.array([3., 3., 0.]) + smoothing)
        / (6 + 3 * smoothing)
    )

    np.testing.assert_allclose(
        fitted.marks["mark"].probabilities[0],
        expected,
    )

    score = evaluate_history(fitted, train, test)
    reused = evaluate_history(
        fitted, train,
        test, reuse_training=True,
    )
    np.testing.assert_allclose(
        reused[:8], score[:8],
        rtol=1e-8, atol=1e-8,
    )

    if smoothing:
        assert score.mark_log_likelihood == pytest.approx(np.log(expected[2]))
        assert np.isfinite(score.log_likelihood)

    else:
        assert np.isneginf(score.log_likelihood)

    assert np.isfinite(score.temporal_log_likelihood)


PROCESS_ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def timestamps(hours):
    return (
        PROCESS_ORIGIN
        + np.rint(
            np.asarray(hours) * 60
        ).astype("timedelta64[m]")
    )


@pytest.fixture
def data():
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
        timestamps([0, 0, 0]),
        timestamps([8, 8, 8]),
        np.arange(3),
        ("A", "B", "C"),
        marks,
    )


@pytest.mark.parametrize("batch", (None, BatchArrival()))
def test_poisson_api(data, batch):
    result = fit_process(*data, batch=batch)

    assert isinstance(result.temporal, DeterministicFit)
    assert result.dimensions == ("A", "B", "C")
    assert result.n_occurrences == 10
    assert result.observation_end == timestamps(8)

    expected_counts = (
        np.array([5, 5, 0])
        if batch is None
        else np.array([3, 4, 0])
    )

    np.testing.assert_allclose(result.temporal.rates, expected_counts / 8)
    assert result.n_arrivals == expected_counts.sum()
    assert result.marks["severity"].categories == ("low", "high", "unused")

    np.testing.assert_allclose(
        result.marks["severity"].probabilities,
        [[.6, .4, 0.], [.2, .8, 0.], [0., 0., 0.]],
    )
    expected_marks = (
        3 * np.log(.6) + 2 * np.log(.4) + np.log(.2)
        + 4 * np.log(.8)
    )
    assert result.mark_log_likelihood == pytest.approx(expected_marks)

    expected_temporal = (
        np.sum(expected_counts[:2] * np.log(expected_counts[:2] / 8))
        - expected_counts.sum()
    )
    assert result.temporal_log_likelihood == pytest.approx(expected_temporal)
    assert result.log_likelihood == pytest.approx(
        expected_temporal + expected_marks + result.batch_log_likelihood
    )


@pytest.mark.parametrize(
    ("calendar", "trend", "cuts"),
    tuple(product((False, True), repeat=3)),
)
def test_deterministic_dispatch(data, calendar, trend, cuts, monkeypatch):
    times, dims, starts, ends, ed, labels, _ = data
    change = ChangePoint([timestamps(4)]) if cuts else None

    temporal = DeterministicFit(
        np.array([.5, .5, 0.]), np.zeros(31 * calendar + trend + cuts),
        -8., starts.min(), 8., None,
    )
    fit = Mock(return_value=temporal)
    monkeypatch.setattr(fit_module, "fit_deterministic", fit)

    result = fit_process(
        times, dims, starts, ends, ed, labels, {},
        periodicity=Calendar(regularization=2.) if calendar else None,
        trend=LinearTrend() if trend else None,
        changepoints=change,
    )
    fit.assert_called_once()
    args, options = fit.call_args

    for actual, expected in zip(
        args[:5],
        (times, dims, starts, ends, ed),
    ):
        np.testing.assert_array_equal(actual, expected)

    assert args[5] == len(labels)
    assert options["calendar"] is calendar
    assert options["trend"] is trend
    assert options["regularization"] == (2. if calendar else 0.)

    if cuts:
        np.testing.assert_array_equal(options["changepoints"], change.dates)

    else:
        assert options["changepoints"] is None

    assert result.temporal is temporal
    assert result.dimensions == labels
    assert result.log_likelihood == temporal.log_likelihood


@pytest.mark.parametrize("cross", (False, True))
def test_hawkes_batch_dispatch(data, cross, monkeypatch):
    times, dims, starts, ends, ed, labels, _ = data
    alpha = np.zeros((3, 3) if cross else 3)

    temporal = HawkesFit(
        np.array([.4, .5, 0.]),
        np.empty(0), alpha, 1., -8.,
        np.zeros(3), starts.min(), 1., None,
    )
    fit = Mock(return_value=temporal)
    monkeypatch.setattr(fit_module, "fit_hawkes", fit)

    result = fit_process(
        *data,
        excitation=ExponentialKernel(cross),
        batch=BatchArrival(),
    )
    mask, _ = prepare_batches(times, dims)
    fit.assert_called_once()
    args, options = fit.call_args

    for actual, expected in zip(
        args[:5],
        (times, dims, starts, ends, ed),
    ):
        np.testing.assert_array_equal(actual, expected)

    assert args[5] == len(labels)
    assert options["cross_excitation"] is cross

    np.testing.assert_array_equal(options["arrival_mask"], mask)
    np.testing.assert_allclose(
        result.batch.mean_sizes,
        [5 / 3, 5 / 4, 1.],
    )
    np.testing.assert_allclose(
        options["batch_mean_sizes"],
        result.batch.mean_sizes,
    )

    assert result.temporal is temporal
    assert result.temporal_log_likelihood == temporal.log_likelihood
    assert result.n_arrivals == mask.sum()


@pytest.mark.parametrize(
    "modulates",
    (("baseline",), ("baseline", "marks"), ("marks",)),
)
def test_latent_dispatch(modulates, monkeypatch):
    times = timestamps([1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2])
    dims = np.zeros(len(times), dtype=int)
    codes = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 1])
    starts, ends = timestamps([0]), timestamps([20])
    probabilities = np.array([[[.3, .7]], [[.3, .7]]])

    temporal = LatentFit(
        np.array([.5]), np.empty(0), np.array([[-.1, .1], [.2, -.2]]),
        np.array([1., 2.]), (probabilities,), None, None, None,
        -10., -8., np.r_[starts, ends], np.array([[.5, .5], [.5, .5]]),
        starts[0], 1., None,
    )

    fit = Mock(return_value=temporal)
    monkeypatch.setattr(fit_module, "fit_latent", fit)
    result = fit_process(
        times, dims, starts, ends, np.array([0]), (None,),
        {"severity": MarkData(("low", "high"), codes)},
        latent=MarkovChain(modulates=modulates),
    )
    fit.assert_called_once()
    _, options = fit.call_args

    assert options["modulate_baseline"] is ("baseline" in modulates)
    assert options["modulate_marks"] is ("marks" in modulates)

    np.testing.assert_array_equal(
        options["mark_codes"][0], codes
    )
    assert options["n_categories"] == (2,)
    assert result.temporal is temporal

    np.testing.assert_allclose(
        result.marks["severity"].probabilities,
        probabilities if "marks" in modulates else probabilities[0],
    )
    assert result.log_likelihood == pytest.approx(temporal.log_likelihood)
    assert result.mark_log_likelihood == pytest.approx(-2.)


@pytest.mark.parametrize("hour", (0, 8, 9))
def test_changepoint_bounds(data, hour):
    with pytest.raises(
        ValueError, match="inside the observation span"
    ):
        fit_process(
            *data,
            changepoints=ChangePoint([timestamps(hour)]),
        )
