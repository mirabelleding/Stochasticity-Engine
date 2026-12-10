from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import approx_fprime
from scipy.special import exprel
from stochasticity_engine.forecast.simulation import simulate_arrivals
from stochasticity_engine.mechanisms.baseline_design import (
    BaselineDesign,
    prepare_design_integral,
)
from stochasticity_engine.mechanisms.latent_gradient import filter_gradient
from stochasticity_engine.mechanisms.latent_state import (
    filter_states,
    stationary_distribution,
)
from stochasticity_engine.specifications import (
    Calendar,
    CappedLinearTrend,
    ChangePoint,
    LinearTrend,
    PiecewiseLinearTrend,
)

ORIGIN = np.datetime64("2026-01-31T23:00", "m")


def times(hours):
    return ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


def design(periodicity=None, trend=None, changepoints=None):
    return BaselineDesign.create(times([0]), times([8]), periodicity, trend, changepoints)


@pytest.mark.parametrize("effect,size", [("level", 1), ("slope", 1), ("both", 2)])
def test_changepoint_basis(effect, size):
    fitted = design(changepoints=ChangePoint(times([2]), effect=effect, regularization=2.))
    values, slopes = fitted.matrices(times([0, 2, 4, 8, 10]))
    level = [0, 1, 1, 1, 1]
    hinge = [0, 0, .25, .75, 1.]
    expected = {"level": [level], "slope": [hinge], "both": [level, hinge]}[effect]
    np.testing.assert_allclose(values.toarray(), np.asarray(expected).T)
    slope = [0, 1/8, 1/8, 1/8, 1/8]
    expected = {"level": [[0]*5], "slope": [slope], "both": [[0]*5, slope]}[effect]
    np.testing.assert_allclose(slopes.toarray(), np.asarray(expected).T)
    assert fitted.n_parameters == size
    penalty, gradient = fitted.penalty(np.ones(size))
    assert penalty == pytest.approx(size)
    np.testing.assert_allclose(gradient, 2.)


@pytest.mark.parametrize("trend,values,slopes", [
    (LinearTrend(regularization=1.), [.0, .25, .5, 1., 1.25], [1/8]*5),
    (CappedLinearTrend(cap=times(4), regularization=1.), [.0, .25, .5, .5, .5], [1/8, 1/8, 0, 0, 0]),
    (PiecewiseLinearTrend(knots=times([4]), regularization=1.),
     [0, .25, .5, 2., 2.75], [1/8, 1/8, 3/8, 3/8, 3/8]),
])
def test_trend_basis(trend, values, slopes):
    fitted = design(trend=trend)
    basis, derivative = fitted.matrices(times([0, 2, 4, 8, 10]))
    params = np.array([1., 2.])[:fitted.size]
    np.testing.assert_allclose(basis @ params, values)
    np.testing.assert_allclose(derivative @ params, slopes)


@pytest.mark.parametrize("components,parameters", [
    (("hour",), 23), (("weekday",), 6), (("month",), 11),
    (("weekday", "hour", "month"), 40), (("weekhour", "month"), 178),
])
def test_calendar_components(components, parameters):
    fitted = design(periodicity=Calendar(components=components, regularization=0., smoothing=1.))
    values, slopes = fitted.matrices(times([0, 1, 2]))
    assert fitted.n_parameters == parameters
    np.testing.assert_allclose(np.asarray(values.sum(axis=1)).ravel(), len(components))
    assert slopes.nnz == 0
    penalty, gradient = fitted.penalty(np.ones(fitted.size))
    assert penalty == pytest.approx(0.)
    np.testing.assert_allclose(gradient, 0.)


def test_calendar_smoothing_wraps_midnight():
    fitted = design(periodicity=Calendar(components=("hour",), regularization=0., smoothing=2.))
    x = np.zeros(24)
    x[0] = 1.
    penalty, gradient = fitted.penalty(x)
    assert penalty == 2.
    assert gradient[0] == 4.
    assert gradient[1] == gradient[-1] == -2.


def test_month_boundary_and_subhour_knot():
    knot = ORIGIN + np.timedelta64(90, "m") + np.timedelta64(1, "s")
    fitted = design(periodicity=Calendar(components=("month",)), trend=PiecewiseLinearTrend(knots=[knot]))
    edges = fitted.boundaries(times(0), times(8))
    np.testing.assert_array_equal(edges, [times(1), knot])
    values, _ = fitted.matrices(times([0, 1]))
    assert values[0, 0] == values[1, 1] == 1


@pytest.mark.parametrize("bad", [
    lambda: Calendar(components=("hour", "weekhour")),
    lambda: Calendar(components=()),
    lambda: Calendar(smoothing=-1.),
    lambda: LinearTrend(regularization=-1.),
    lambda: ChangePoint(times([2]), effect="invalid"),
    lambda: ChangePoint(times([2]), regularization=np.inf),
    lambda: PiecewiseLinearTrend(knots=times([3, 2])),
    lambda: design(trend=CappedLinearTrend(cap=times(8))),
    lambda: design(trend=PiecewiseLinearTrend(knots=times([2])),
                   changepoints=ChangePoint(times([2]), effect="slope")),
])
def test_invalid_specifications(bad):
    with pytest.raises(ValueError):
        bad()


def test_integral_and_gradient():
    fitted = design(
        Calendar(components=("hour", "month"), smoothing=.2),
        PiecewiseLinearTrend(knots=times([4]), regularization=.3),
        ChangePoint(times([2]), effect="both", regularization=.4),
    )
    starts, ends, dims = times([0, 1]), times([7, 8]), np.arange(2)
    totals = np.array([2., 3.])
    evaluate, _, _ = prepare_design_integral(fitted, starts, ends, dims, totals)
    params = np.random.default_rng(7).normal(0, .2, fitted.size)
    log_totals, gradient, _ = evaluate(params)
    expected = []

    for a, b in [(0, 7), (1, 8)]:
        integral = 0.

        for h in range(a, b):
            # Calendar boundaries are on the hour. Trend and changepoint knots here are too.
            v, m = fitted.matrices(times([h]))
            level, slope = (v @ params).item(), (m @ params).item()
            integral += quad(lambda t: np.exp(level + slope*t), 0, 1)[0]

        expected.append(integral)

    np.testing.assert_allclose(np.exp(log_totals), expected)
    numerical = approx_fprime(params, lambda x: totals @ evaluate(x)[0], 1e-6)
    np.testing.assert_allclose(gradient, numerical, atol=2e-6)
    penalty, grad = fitted.penalty(params)
    numerical = approx_fprime(params, lambda x: fitted.penalty(x)[0], 1e-6)
    np.testing.assert_allclose(grad, numerical, atol=3e-6)
    assert penalty > 0.


@pytest.mark.parametrize("slopes", [np.zeros(3), np.array([.2, 0., -.1]), np.array([.1, -.2, .3])])
def test_latent_interval_slopes(slopes):
    q = np.array([[-.3, .3], [.2, -.2]])
    durations = np.array([2., 1.5, 4.])
    hazards = np.array([[.3, .8], [.5, 1.2], [.2, .6]])
    emissions = np.array([[0., 0.], [-.3, .2], [.1, -.2], [0., 0.]])
    initial = stationary_distribution(q)

    def likelihood(x):
        return filter_states(q, initial, durations, hazards, emissions, slope=x)[0]

    result = filter_gradient(q, durations, hazards, emissions, slope=slopes, trend=True)
    assert result.log_likelihood == pytest.approx(likelihood(slopes), abs=1e-7)
    numerical = np.array([
        (likelihood(slopes + step) - likelihood(slopes - step)) / 2e-5
        for step in 1e-5 * np.eye(3)
    ])
    np.testing.assert_allclose(result.slope, numerical, atol=2e-5, rtol=2e-5)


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
            np.ones((1, 1)), 0., rng, 100, interval_slopes=slopes,
        )
        sizes.append(len(path.times))

    duration = np.diff(boundaries)
    expected = np.sum(baseline[:-1, 0] * duration * exprel(slopes * duration))
    assert np.mean(sizes) == pytest.approx(expected, abs=.25)
