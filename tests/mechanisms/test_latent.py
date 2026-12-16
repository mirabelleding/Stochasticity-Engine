from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from stochasticity_engine.core.specifications import (
    LogarithmicTrend,
    PolynomialTrend,
    SaturatingTrend,
)
from stochasticity_engine.mechanisms import latent as latent_state
from stochasticity_engine.mechanisms.baseline import BaselineDesign
from stochasticity_engine.mechanisms.latent import (
    _propagators,
    _step_agreement,
    filter_gradient,
    filter_states,
    generator,
    stationary_distribution,
)
from stochasticity_engine.mechanisms.trend import elapsed_hours


def test_generator_and_stationarity():
    q = generator(np.array([
        [0., 2., 1.],
        [3., 0., 4.],
        [1., 2., 0.],
    ]))
    p = stationary_distribution(q)
    np.testing.assert_allclose(q.sum(axis=1), 0.)
    np.testing.assert_allclose(p @ q, 0., atol=1e-14)
    assert p.sum() == pytest.approx(1.)
    assert np.all(p > 0)


def test_filter_matches_matrix_product():
    q = generator(np.array([[0., .4], [.2, 0.]]))
    p = np.array([.6, .4])
    durations = np.array([2., 4., 1.])
    hazards = np.array([[.3, 1.5], [0., 0.], [.2, 1.]])
    emissions = np.log(np.array([
        [.2, 1.],
        [.8, .3],
        [1., 1.],
        [.3, 2.],
    ]))
    mass = p * np.exp(emissions[0])

    for dt, h, emission in zip(durations, hazards, emissions[1:]):
        mass = mass @ expm((q - np.diag(h)) * dt) * np.exp(emission)
    ll, filtered = filter_states(
        q, p, durations,
        hazards, emissions,
        return_states=True,
    )
    assert ll == pytest.approx(np.log(mass.sum()))
    np.testing.assert_allclose(filtered[-1], mass / mass.sum())
    np.testing.assert_allclose(filtered.sum(axis=1), 1.)


def test_absence_propagates_without_survival_penalty():
    q = generator(np.array([[0., .4], [.2, 0.]]))
    p = np.array([1., 0.])
    ll, terminal = filter_states(
        q, p,
        np.array([5.]),
        np.zeros((1, 2)),
        np.zeros((2, 2)),
    )
    assert ll == pytest.approx(0., abs=1e-12)
    np.testing.assert_allclose(terminal, p @ expm(q * 5.))


def test_long_exposure_no_underflow():
    q = generator(np.array([[0., .4], [.2, 0.]]))
    p = stationary_distribution(q)
    h = np.array([[1., 2.]])
    ll, terminal = filter_states(
        q, p,
        np.array([10000.]),
        h,
        np.zeros((2, 2)),
    )
    assert np.isfinite(ll) and ll < -10000
    assert terminal.sum() == pytest.approx(1.)


@pytest.mark.parametrize("slope", [-.4, .25])
def test_trend_filter_against_unnormalized_ode(slope):
    q = generator(np.array([[0., .4], [.2, 0.]]))
    p = np.array([.6, .4])
    hazard = np.array([.3, 1.5])
    dt = 3.
    result = solve_ivp(
        lambda t, mass: mass @ (q - np.diag(hazard * np.exp(slope*t))),
                       (0., dt), p,
                       rtol=1e-11,
                       atol=1e-13)
    mass = result.y[:, -1]
    ll, terminal = filter_states(
        q, p,
        np.array([dt]),
        hazard[None],
        np.zeros((2, 2)),
        slope=slope,
    )
    assert ll == pytest.approx(np.log(mass.sum()), abs=1e-7)
    np.testing.assert_allclose(terminal, mass / mass.sum(), atol=1e-7)


def test_reducible_generator_long_interval():
    q = np.zeros((2, 2))
    ll, terminal = filter_states(
        q,
        np.array([0., 1.]),
        np.array([2000.]),
        np.array([[1., 2.]]),
        np.zeros((2, 2)),
    )
    assert ll == pytest.approx(-4000.)
    np.testing.assert_array_equal(terminal, [0., 1.])


@pytest.mark.parametrize(
    ("slope", "common"),
    tuple(product((-.1, .1), (100., 1e6))),
)
def test_large_common_hazard(slope, common):
    q = generator(np.array([[0., .1], [.2, 0.]]))
    initial = np.array([.6, .4])
    relative = np.array([0., 1.])
    durations = np.array([1., 1.])
    hazards = np.stack((
        common + relative,
        (common + relative) * np.exp(slope),
    ))

    def derivative(t, mass):
        return mass @ (
            q - np.diag(relative * np.exp(slope * t))
        )

    reference = solve_ivp(
        derivative, (0., 2.), initial,
        rtol=1e-11,
        atol=1e-13,
    ).y[:, -1]
    expected = (
        np.log(reference.sum())
        - common * np.expm1(2 * slope) / slope
    )
    likelihood, states = filter_states(
        q, initial, durations, hazards,
        np.zeros((3, 2)),
        slope=slope,
        return_states=True,
    )

    assert likelihood == pytest.approx(expected, rel=1e-10, abs=1e-8)
    np.testing.assert_allclose(
        states[-1], reference / reference.sum(),
        atol=1e-8,
    )
    np.testing.assert_allclose(states.sum(axis=1), 1.)


def test_large_hazard_contrast():
    q = generator(np.array([[0., .1], [.2, 0.]]))
    initial = np.array([.6, .4])
    hazard = np.array([100., 200.])
    slope = .1

    def derivative(t, mass):
        return mass @ (
            q - np.diag((hazard - 100.) * np.exp(slope * t))
        )

    reference = solve_ivp(
        derivative, (0., 1.), initial,
        rtol=1e-11,
        atol=1e-13,
    ).y[:, -1]
    expected = (
        np.log(reference.sum())
        - 100. * np.expm1(slope) / slope
    )
    likelihood, states = filter_states(
        q, initial, np.array([1.]), hazard[None],
        np.zeros((2, 2)),
        slope=slope,
    )

    assert likelihood == pytest.approx(expected, abs=1e-8)
    np.testing.assert_allclose(
        states, reference / reference.sum(),
        atol=1e-8,
    )


def test_invalid_solver_output_rejected(monkeypatch):


    monkeypatch.setattr(
        latent_state, "solve_ivp",
        lambda *args, **kwargs: SimpleNamespace(
            success=True,
            y=np.array([[np.nan], [np.nan], [np.nan]]),
        ),
    )

    with pytest.raises(
        FloatingPointError,
        match="Invalid latent-state ODE solution",
    ):
        filter_states(
            generator(np.array([[0., .1], [.2, 0.]])),
            np.array([.6, .4]), np.array([1., 1.]),
            np.array([[1., 2.], [1., 2.]]),
            np.zeros((3, 2)),
            slope=.1,
        )


@pytest.mark.parametrize(
    "slopes",
    [np.zeros(3), np.array([.2, 0., -.1]), np.array([.1, -.2, .3])],
)
def test_latent_interval_slopes(slopes):
    q = np.array([[-.3, .3], [.2, -.2]])
    durations = np.array([2., 1.5, 4.])
    hazards = np.array([[.3, .8], [.5, 1.2], [.2, .6]])
    emissions = np.array([
        [0., 0.],
        [-.3, .2],
        [.1, -.2],
        [0., 0.],
    ])
    initial = stationary_distribution(q)

    def likelihood(x):
        return filter_states(
            q, initial, durations,
            hazards, emissions,
            slope=x,
        )[0]

    result = filter_gradient(
        q, durations, hazards,
        emissions,
        slope=slopes,
        trend=True,
    )
    assert result.log_likelihood == pytest.approx(
        likelihood(slopes),
        abs=1e-7,
    )
    numerical = np.array([
        (likelihood(slopes + step) - likelihood(slopes - step)) / 2e-5
        for step in 1e-5 * np.eye(3)
    ])
    np.testing.assert_allclose(
        result.slope,
        numerical,
        atol=2e-5,
        rtol=2e-5,
    )


@pytest.mark.parametrize("states", (2, 3, 4))
def test_step_agreement(states):
    rng = np.random.default_rng(7)
    coarse = rng.uniform(0., 1., (8, 2, states, states))
    fine = np.repeat(np.eye(states)[None, None], 32, axis=0).reshape(
        16, 2, states,
        states,
    )
    fine[::2] = coarse
    fine[3, 1, 0, 0] += .01
    whole = coarse[:, 0] @ coarse[:, 1]
    halves = fine[:, 0] @ fine[:, 1]
    refined = halves[::2] @ halves[1::2]
    expected = (
        np.max(np.abs(whole - refined), axis=(1, 2))
        <= 1e-8 * np.max(np.abs(refined), axis=(1, 2))
    )
    np.testing.assert_array_equal(
        _step_agreement(coarse, fine),
        expected,
    )


@pytest.mark.parametrize("slope", (-.3, 0., .25))
def test_filter_gradient_matches_reference(slope):
    q = generator(np.array([
        [0., .1, .3], [.2, 0., .4], [.3, .2, 0.],
    ]))
    durations = np.array([.5, 2., 1., 8.])
    hazards = np.array([
        [.1, .4, 1.2], [.5, 1., 2.], [0., 0., 0.], [.3, .7, 1.3],
    ])
    emissions = np.random.default_rng(4).normal(size=(5, 3))
    result = filter_gradient(
        q, durations, hazards,
        emissions,
        slope=slope,
        trend=True,
    )
    expected, _ = filter_states(
        q, stationary_distribution(q), durations, hazards, emissions,
        slope=slope,
    )
    assert result.log_likelihood == pytest.approx(expected, abs=1e-7)
    np.testing.assert_allclose(
        result.emissions.sum(axis=1),
        1.,
        atol=1e-10,
    )

    def likelihood(s):
        ll, _ = filter_states(
            q, stationary_distribution(q),
            durations, hazards, emissions,
            slope=s,
        )

        return ll

    step = 1e-4
    expected_slope = ((
        likelihood(slope + step)
        - likelihood(slope - step)
    )) / (2 * step)
    assert result.slope == pytest.approx(
        expected_slope,
        rel=2e-5,
        abs=1e-5,
    )


@pytest.mark.parametrize("common", (100., 1e6))
def test_gradient_large_common_hazard(common):
    q = generator(np.array([[0., .1], [.2, 0.]]))
    durations = np.array([1., 1.])
    hazards = np.array([[common, common + 1.], [common, common + 1.]])
    emissions = np.zeros((3, 2))
    result = filter_gradient(
        q, durations, hazards,
        emissions,
        slope=.1,
        trend=True,
    )
    expected, _ = filter_states(
        q, stationary_distribution(q), durations, hazards, emissions,
        slope=.1,
    )
    assert result.log_likelihood == pytest.approx(expected, abs=1e-7)
    np.testing.assert_allclose(
        result.hazards.sum(axis=1), -np.expm1(.1) / .1,
    )
    assert np.isfinite(result.generator).all()
    assert np.isfinite(result.slope)


@pytest.mark.parametrize("states", (2, 3, 4))
@pytest.mark.parametrize("slopes", [
    [0., 0., 0., 0., 0.],
    [0., .12, 0., -.1, 0.],
    [.08, .12, -.06, -.1, .03],
])
def test_interval_gradient(states, slopes):
    rng = np.random.default_rng(7)
    q = generator(
        rng.uniform(.02, .3, (states, states))
        * (1 - np.eye(states))
    )
    durations = np.array([.5, 2., 1., 3., 2.])
    hazards = rng.uniform(.1, .5, (len(durations), states))
    hazards[2] = 0.
    hazards[4] = .2
    slopes = np.asarray(slopes)
    emissions = rng.normal(0., .3, (len(durations) + 1, states))
    result = filter_gradient(
        q,
        durations,
        hazards,
        emissions,
        slope=slopes,
        trend=True,
    )

    def likelihood(generator, rates, trend):
        return filter_states(
            generator,
            stationary_distribution(generator),
            durations,
            rates,
            emissions,
            slope=trend,
        )[0]

    assert result.log_likelihood == pytest.approx(
        likelihood(q, hazards, slopes),
        abs=1e-7,
    )
    np.testing.assert_allclose(
        result.emissions.sum(axis=1),
        1.,
        atol=1e-10,
    )
    step = 1e-5

    for i in range(len(slopes)):
        delta = step * np.eye(len(slopes))[i]
        numerical = (
            likelihood(q, hazards, slopes + delta)
            - likelihood(q, hazards, slopes - delta)
        ) / (2 * step)
        assert result.slope[i] == pytest.approx(
            numerical,
            abs=2e-5,
            rel=2e-5,
        )

    for i, j in product(range(len(hazards)), range(states)):
        delta = np.zeros_like(hazards)
        delta[i, j] = step
        numerical = (
            likelihood(q, hazards + delta, slopes)
            - likelihood(q, hazards - delta, slopes)
        ) / (2 * step)
        assert result.hazards[i, j] == pytest.approx(
            numerical,
            abs=2e-5,
            rel=2e-5,
        )

    for i, j in product(range(states), repeat=2):
        if i == j:
            continue

        delta = np.zeros_like(q)
        delta[i, j], delta[i, i] = step, -step
        numerical = (
            likelihood(q + delta, hazards, slopes)
            - likelihood(q - delta, hazards, slopes)
        ) / (2 * step)
        analytical = result.generator[i, j] - result.generator[i, i]
        assert analytical == pytest.approx(
            numerical,
            abs=2e-5,
            rel=2e-5,
        )


def test_constant_intervals_use_single_exact_step():
    q = generator(np.array([[0., .1], [.2, 0.]]))
    durations = np.ones(5)
    relative = np.array([
        [0., .3],
        [0., .3],
        [0., 0.],
        [0., .3],
        [0., .3],
    ])
    slopes = np.array([0., .1, 0., -.1, 0.])
    rows, _, transitions, _, _, _ = _propagators(
        q, relative, durations, slopes, True,
    )
    assert np.all(np.diff(rows) >= 0)

    for i in (0, 2, 4):
        assert np.count_nonzero(rows == i) == 1
        np.testing.assert_allclose(
            transitions[rows == i][0],
            expm(q - np.diag(relative[i])),
            atol=1e-14,
        )

    np.testing.assert_array_equal(
        transitions[rows == 0],
        transitions[rows == 4],
    )


ORIGIN = np.datetime64("2026-01-31T23:00:00.123456789", "ns")


def times(hours):
    return ORIGIN + np.rint(np.asarray(hours) * 3.6e12).astype(
        "timedelta64[ns]",
    )


def make_design(trend, periodicity=None, changepoints=None):
    return BaselineDesign.create(
        times([0]), times([8]), periodicity, trend, changepoints,
    )


@pytest.mark.parametrize("trend", (
    PolynomialTrend(tolerance=1e-3),
    LogarithmicTrend(tolerance=1e-3),
    SaturatingTrend(tolerance=1e-3),
))
def test_nonlinear_latent_gradient(trend):
    design = make_design(trend)
    boundaries = np.unique(
        np.r_[
            times([0., 3., 8.]),
            design.boundaries(times(0), times(8)),
        ],
    )
    event = np.searchsorted(boundaries, times(3.))
    durations = elapsed_hours(boundaries[1:], boundaries[:-1])
    values, slopes = design.matrices(boundaries)
    q = np.array([[-.3, .3], [.2, -.2]])
    rates = np.array([.3, .8])
    params = np.linspace(.2, .6, design.size)

    def evaluate(x, gradient=False):
        hazards = np.exp(values[:-1] @ x)[:, None] * rates
        local = slopes[:-1] @ x
        emissions = np.zeros((len(boundaries), len(q)))
        emissions[event] = np.log(rates) + (values[event] @ x).item()

        if gradient:
            result = filter_gradient(
                q, durations, hazards,
                emissions,
                slope=local,
                trend=True,
            )
            derivative = (
                values[:-1].T @ np.sum(hazards * result.hazards, axis=1)
                + slopes[:-1].T @ result.slope
                + values[event].toarray().ravel()
            )

            return result.log_likelihood, derivative

        return filter_states(
            q,
            stationary_distribution(q),
            durations,
            hazards,
            emissions,
            slope=local,
        )[0]

    ll, derivative = evaluate(params, gradient=True)
    assert ll == pytest.approx(evaluate(params), abs=1e-7)
    numerical = np.array([
        (evaluate(params + step) - evaluate(params - step)) / 2e-5
        for step in 1e-5 * np.eye(design.size)
    ])
    np.testing.assert_allclose(
        derivative,
        numerical,
        atol=2e-5,
        rtol=2e-5,
    )
