from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import exprel
from stochasticity_engine.core.specifications import (
    BatchArrival,
    LogarithmicTrend,
    PolynomialTrend,
    SaturatingTrend,
)
from stochasticity_engine.evaluation.likelihood import History
from stochasticity_engine.forecast.prediction import (
    prepare_future,
    simulate_process,
)
from stochasticity_engine.forecast.simulation import (
    simulate_arrivals,
    simulate_paths,
)
from stochasticity_engine.inference.deterministic import DeterministicFit
from stochasticity_engine.inference.fit import ProcessFit, fit_process
from stochasticity_engine.mechanisms.baseline import BaselineDesign
from stochasticity_engine.mechanisms.trend import elapsed_hours

FORECAST_ORIGIN = np.datetime64("2026-01-05T00:00:00", "ns")
END = FORECAST_ORIGIN + np.timedelta64(4, "h")


def fitted(temporal, *, batch=None, marks=None):
    return ProcessFit(
        tuple(range(len(temporal.rates))),
        FORECAST_ORIGIN, 10, 10,
        temporal, marks or {}, batch, 0.,
    )


def deterministic(rates, params=()):
    return DeterministicFit(
        np.array(rates, dtype=float),
        np.asarray(params, dtype=float),
        0.,
        FORECAST_ORIGIN - np.timedelta64(10, "h"),
        10.,
        None,
    )


def test_seed_and_window():
    model = fitted(deterministic([5.]))
    start = FORECAST_ORIGIN + np.timedelta64(1, "h")
    one, dims, _ = simulate_process(model, start, END, seed=42)
    two, _, _ = simulate_process(model, start, END, seed=42)

    np.testing.assert_array_equal(one, two)
    assert np.all((one >= start) & (one < END))
    assert np.all(dims == 0)


def test_simulation_limit():
    with pytest.raises(RuntimeError, match="max_arrivals"):
        simulate_process(
            fitted(deterministic([100.])),
            FORECAST_ORIGIN, END,
            seed=1,
            max_arrivals=1,
        )


@pytest.mark.intensive
def test_simulation_interval_slopes():
    boundaries = np.array([0., 2., 5.])
    baseline = np.array([[1.], [2.], [1.]])
    slopes = np.array([.3, -.2])
    rng = np.random.default_rng(7)
    sizes = []

    for _ in range(2000):
        path = simulate_arrivals(
            boundaries, baseline, 0., np.zeros((1, 1)), np.ones(1), np.ones(1),
            np.zeros(1), 0., np.zeros(1), np.ones(1, dtype=np.int64),
            np.ones((1, 1)), 0., rng, 100,
            interval_slopes=slopes,
        )
        sizes.append(len(path.times))

    duration = np.diff(boundaries)
    expected = np.sum(baseline[:-1, 0] * duration * exprel(slopes * duration))
    assert np.mean(sizes) == pytest.approx(expected, abs=.25)


DISTRIBUTION_ORIGIN = np.datetime64("2026-01-05T00:00", "us")


def history(events, start, end):
    return History(
        DISTRIBUTION_ORIGIN + np.asarray(events, dtype="timedelta64[h]"),
        np.zeros(len(events), dtype=np.int64),
        np.array([DISTRIBUTION_ORIGIN + np.timedelta64(start, "h")]),
        np.array([DISTRIBUTION_ORIGIN + np.timedelta64(end, "h")]),
        np.array([0]), {},
    )


@pytest.mark.intensive
@pytest.mark.parametrize("distribution", ("geometric", "shifted_poisson"))
def test_unbounded_batch_sampling(distribution):

    training = history([1], 0, 2)
    fitted = fit_process(
        *training[:5],
        (None,),
        {},
        batch=BatchArrival(distribution=distribution),
    )
    future = prepare_future(
        fitted,
        training.ends[0],
        training.ends[0] + np.timedelta64(2000, "h"),
    )
    path = simulate_arrivals(
        future.boundaries,
        future.baseline,
        future.slope,
        future.q,
        future.initial_cdf,
        future.multipliers,
        future.alpha,
        future.beta,
        future.terminal,
        future.support,
        future.batch_cdf,
        0.,
        np.random.default_rng(7),
        100_000,
        future.batch_kind,
        future.batch_parameter,
    )

    assert path.sizes.max() > fitted.batch.sizes.max()
    assert path.sizes.mean() == pytest.approx(
        fitted.batch.mean_sizes.item(),
        rel=.06,
    )


@pytest.mark.parametrize(
    "cross, batch_kind",
    list(product((False, True), (0, 1, 2))),
)
def test_compiled_path_aggregation(cross, batch_kind):
    boundaries = np.linspace(0., 12., 25)
    edges = np.arange(2., 13.)
    baseline = np.full(
        (len(boundaries), 3), .1
    )
    alpha = (
        np.full((3, 3), .05)
        if cross else np.full(3, .1)
    )

    args = (
        boundaries,
        baseline,
        0.,
        np.array([[-.2, .2], [.1, -.1]]),
        np.array([1/3, 1.]),
        np.array([1., 2.]),
        alpha,
        .5,
        np.zeros(3),
        np.array([1, 2]),
        np.tile([.6, 1.], (3, 1)),
        2.,
    )

    extra = (
        100_000,
        batch_kind,
        np.full(3, .65),
        np.linspace(-.01, .01, 24)
    )

    n = 20
    actual = simulate_paths(
        *args, np.random.default_rng(7),
        *extra, edges, n,
    )
    rng = np.random.default_rng(7)
    counts = np.zeros(n, dtype=np.int64)
    hourly = np.zeros(
        (n, len(edges) - 1), dtype=np.int64
    )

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


NONLINEAR_ORIGIN = np.datetime64("2026-01-31T23:00:00.123456789", "ns")


def times(hours):
    return NONLINEAR_ORIGIN + np.rint(np.asarray(hours) * 3.6e12).astype(
        "timedelta64[ns]",
    )


def make_design(trend, periodicity=None, changepoints=None):
    return BaselineDesign.create(
        times([0]), times([8]),
        periodicity, trend, changepoints,
    )


def exact_basis(trend, x):
    x = np.asarray(x)

    if isinstance(trend, PolynomialTrend):
        return x[..., None] ** np.arange(1, trend.degree + 1)

    if isinstance(trend, LogarithmicTrend):
        return np.log1p(trend.rate * x)[..., None]

    return -np.expm1(-trend.rate * x)[..., None]


@pytest.mark.intensive
@pytest.mark.parametrize("trend", (
    PolynomialTrend(tolerance=1e-3),
    LogarithmicTrend(tolerance=1e-3),
    SaturatingTrend(tolerance=1e-3),
))
def test_nonlinear_simulation(trend):
    design = make_design(trend)
    timestamps = np.r_[
        times(0),
        design.boundaries(
            times(0),
            times(8),
        ),
        times(8)
    ]

    boundaries = elapsed_hours(timestamps, NONLINEAR_ORIGIN)
    values, slopes = design.matrices(timestamps)
    params = np.full(design.size, .4)
    baseline = .5 * np.exp(values @ params)[:, None]
    local = slopes[:-1] @ params
    rng = np.random.default_rng(7)
    counts = []

    for _ in range(1500):
        path = simulate_arrivals(
            boundaries, baseline, 0., np.zeros((1, 1)), np.ones(1), np.ones(1),
            np.zeros(1), 0., np.zeros(1), np.ones(1, dtype=np.int64),
            np.ones((1, 1)), 0., rng, 100,
            interval_slopes=local,
        )
        counts.append(len(path.times))

    expected = quad(
        lambda t: .5 * np.exp(
            exact_basis(trend, t / 8) @ params,
        ), 0, 8)[0]

    assert np.mean(counts) == pytest.approx(expected, abs=.25)
