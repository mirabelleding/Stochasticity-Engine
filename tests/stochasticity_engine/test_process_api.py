from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from itertools import product

import numpy as np
import pytest
from stochasticity_engine import (
    BatchArrival,
    Calendar,
    ChangePoint,
    ExponentialKernel,
    LinearTrend,
    MarkovChain,
    TemporalPointProcess,
)
from stochasticity_engine.inference.deterministic import (
    DeterministicFit,
    fit_deterministic,
)
from stochasticity_engine.inference.hawkes import HawkesFit, fit_hawkes
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.inference.process import MarkData, fit_process
from stochasticity_engine.mechanisms.batch import prepare_batches
from stochasticity_engine.mechanisms.excitation import (
    excitation_terms,
    prepare_excitation,
)

ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def timestamps(hours):
    return ORIGIN + np.rint(np.asarray(hours) * 60).astype("timedelta64[m]")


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
        timestamps([0, 0, 0]), timestamps([8, 8, 8]),
        np.arange(3), ("A", "B", "C"), marks,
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
    expected_marks = 3 * np.log(.6) + 2 * np.log(.4) + np.log(.2) + 4 * np.log(.8)
    assert result.mark_log_likelihood == pytest.approx(expected_marks)
    expected_temporal = (
        np.sum(expected_counts[:2] * np.log(expected_counts[:2] / 8))
        - expected_counts.sum()
    )
    assert result.temporal_log_likelihood == pytest.approx(expected_temporal)
    assert result.log_likelihood == pytest.approx(
        expected_temporal + expected_marks + result.batch_log_likelihood
    )


@pytest.mark.parametrize(("calendar", "trend", "cuts"), tuple(product((False, True), repeat=3)))
def test_deterministic_dispatch(data, calendar, trend, cuts):
    times, dims, starts, ends, ed, labels, _ = data
    change = ChangePoint([timestamps(4)]) if cuts else None
    result = fit_process(
        times, dims, starts, ends, ed, labels, {},
        periodicity=Calendar(regularization=2.) if calendar else None,
        trend=LinearTrend() if trend else None,
        changepoints=change,
    )
    direct = fit_deterministic(
        times, dims, starts, ends, ed, len(labels),
        calendar=calendar, trend=trend,
        changepoints=np.array(change.dates) if cuts else None,
        regularization=2. if calendar else 0.,
    )
    np.testing.assert_allclose(result.temporal.rates, direct.rates)
    np.testing.assert_allclose(result.temporal.params, direct.params)
    assert result.log_likelihood == pytest.approx(direct.log_likelihood)


@pytest.mark.parametrize("cross", (False, True))
def test_hawkes_batch_dispatch(data, cross):
    times, dims, starts, ends, ed, labels, _ = data
    result = fit_process(*data, excitation=ExponentialKernel(cross), batch=BatchArrival())
    fitted = result.temporal
    mask, _ = prepare_batches(times, dims)
    np.testing.assert_allclose(result.batch.mean_sizes, [5/3, 5/4, 1.])
    direct = fit_hawkes(
        times, dims, starts, ends, ed, len(labels),
        cross_excitation=cross, arrival_mask=mask, regularization=0.,
        batch_mean_sizes=result.batch.mean_sizes,
    )
    assert isinstance(fitted, HawkesFit)
    np.testing.assert_allclose(fitted.alpha, direct.alpha, atol=1e-12)
    np.testing.assert_allclose(fitted.terminal_excitation, direct.terminal_excitation, atol=1e-12)
    assert result.temporal_log_likelihood == pytest.approx(direct.log_likelihood)
    event, integral, _ = excitation_terms(
        *prepare_excitation(times, dims, starts, ends, ed), fitted.alpha, fitted.beta,
    )
    expected = (
        np.log(fitted.rates[dims[mask]] + event[mask]).sum()
        - 8 * fitted.rates.sum()
        - integral.sum()
    )
    assert result.temporal_log_likelihood == pytest.approx(expected)


@pytest.mark.parametrize("modulates", (("baseline",), ("baseline", "marks"), ("marks",)))
def test_latent_dispatch(modulates):
    times = timestamps([1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2])
    dims = np.zeros(len(times), dtype=int)
    codes = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 1])
    result = fit_process(
        times, dims, timestamps([0]), timestamps([20]), np.array([0]), (None,),
        {"severity": MarkData(("low", "high"), codes)},
        latent=MarkovChain(modulates=modulates),
    )
    fitted = result.temporal
    assert isinstance(fitted, LatentFit)
    probabilities = result.marks["severity"].probabilities

    if "marks" in modulates:
        assert probabilities.shape == (2, 1, 2)
        np.testing.assert_allclose(probabilities, fitted.mark_probabilities[0])

    else:
        np.testing.assert_allclose(probabilities, [[.3, .7]])

    assert result.log_likelihood == pytest.approx(fitted.log_likelihood)
    assert result.temporal_log_likelihood == pytest.approx(fitted.temporal_log_likelihood)
    assert result.mark_log_likelihood == pytest.approx(
        fitted.log_likelihood - fitted.temporal_log_likelihood
    )


def test_latent_hawkes_batch_dispatch():
    times = timestamps([1., 1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2])
    dims = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    starts, ends = timestamps([0, 0]), timestamps([20, 20])
    result = fit_process(
        times, dims, starts, ends, np.arange(2), ("A", "B"), {},
        excitation=ExponentialKernel(True), latent=MarkovChain(), batch=BatchArrival(),
    )
    assert result.n_arrivals == 10
    assert result.n_occurrences == 11
    assert isinstance(result.temporal, LatentFit)
    assert result.temporal.alpha.shape == (2, 2)
    assert result.log_likelihood == pytest.approx(
        result.temporal.log_likelihood + result.batch.log_likelihood
    )
    assert result.mark_log_likelihood == pytest.approx(0.)


@pytest.mark.parametrize("factory", (
    lambda: Calendar(-1.),
    lambda: Calendar(np.nan),
    lambda: ExponentialKernel("yes"),
    lambda: MarkovChain(kind="dtmc"),
    lambda: MarkovChain(states=1),
    lambda: MarkovChain(states=2.5),
    lambda: MarkovChain(modulates=()),
    lambda: MarkovChain(modulates=("excitation",)),
    lambda: MarkovChain(modulates=("marks", "marks")),
    lambda: MarkovChain(maxiter=0),
    lambda: MarkovChain(mark_regularization=-1),
    lambda: BatchArrival("poisson"),
    lambda: ChangePoint([]),
    lambda: ChangePoint("2026-01-05"),
    lambda: ChangePoint(["NaT"]),
    lambda: ChangePoint(["2026-01-05", "2026-01-05"]),
    lambda: ChangePoint(["2026-01-06", "2026-01-05"]),
    lambda: ChangePoint(["2026-01-05T12:00:00Z"]),
    lambda: ChangePoint([datetime(2026, 1, 5, tzinfo=timezone.utc)]),
))
def test_invalid_specification(factory):
    with pytest.raises((ValueError, TypeError)):
        factory()


def test_immutable_specifications():
    specification = MarkovChain(modulates=["baseline", "marks"])
    assert specification.modulates == ("baseline", "marks")

    with pytest.raises(FrozenInstanceError):
        specification.states = 4

    dates = ["2026-01-05T00:00:00.000000001", "2026-01-05T00:00:00.000000002"]
    cuts = ChangePoint(dates)
    assert cuts.dates[1] - cuts.dates[0] == np.timedelta64(1, "ns")
    dates.clear()
    assert len(cuts.dates) == 2


@pytest.mark.parametrize("hour", (0, 8, 9))
def test_changepoint_bounds(data, hour):
    with pytest.raises(ValueError, match="inside the observation span"):
        fit_process(*data, changepoints=ChangePoint([timestamps(hour)]))


def test_model_with_polars():
    pl = pytest.importorskip("polars")
    occurrences = pl.DataFrame({
        "time": ["2026-01-05 01:00", "2026-01-05 01:00", "2026-01-05 03:00"],
        "sensor": ["A", "A", "B"],
        "severity": pl.Series(
            ["high", "low", "high"],
            dtype=pl.Enum(["low", "high", "unused"]),
        ),
    })
    exposure = pl.DataFrame({
        "sensor": ["B", "C", "A"],
        "start": ["2026-01-05 00:00"] * 3,
        "end": ["2026-01-05 04:00"] * 3,
    })
    model = TemporalPointProcess(
        occurrences, exposure,
        timestamp="time", dimension="sensor", marks="severity",
        batch=BatchArrival(),
    )

    with pytest.raises(RuntimeError, match="fit"):
        _ = model.result

    assert model.fit() is model
    assert model.result.dimensions == ("A", "B", "C")
    assert model.result.n_occurrences == 3
    assert model.result.n_arrivals == 2
    np.testing.assert_allclose(model.result.temporal.rates, [.25, .25, 0.])
    np.testing.assert_allclose(
        model.result.marks["severity"].probabilities,
        [[.5, .5, 0.], [0., 1., 0.], [0., 0., 0.]],
    )


def test_invalid_public_configuration():
    pytest.importorskip("polars")
    data = {"time": ["2026-01-05 01:00", "2026-01-05 02:00"]}

    with pytest.raises(TypeError, match="trend"):
        TemporalPointProcess(data, timestamp="time", trend=True)

    with pytest.raises(ValueError, match="observed marks"):
        TemporalPointProcess(data, timestamp="time", latent=MarkovChain(modulates=("marks",)))


def test_model_inferred_exposure():
    pytest.importorskip("polars")
    model = TemporalPointProcess(
        {"time": ["2026-01-05 01:00", "2026-01-05 03:00"]},
        timestamp="time",
    ).fit()
    assert model.result.dimensions == (None,)
    assert model.result.n_arrivals == 2
    assert model.result.observation_end == np.datetime64("2026-01-05T03:00:01")
    np.testing.assert_allclose(
        model.result.temporal.rates, [2 / (2 + 1 / 3600)],
    )
