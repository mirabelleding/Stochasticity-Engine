from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from stochasticity_engine import Calendar, CappedLinearTrend, ChangePoint
from stochasticity_engine.evaluation.likelihood import History
from stochasticity_engine.inference import latent
from stochasticity_engine.inference.latent import (
    fit_latent,
    prepare_latent,
    prepare_latent_parameters,
)
from stochasticity_engine.mechanisms.baseline import BaselineDesign
from stochasticity_engine.mechanisms.excitation import (
    excitation_terms,
    prepare_excitation,
)
from stochasticity_engine.mechanisms.latent import (
    generator,
    stationary_distribution,
)
from stochasticity_engine.mechanisms.periodicity import weekly_hour_index

ORIGIN = np.datetime64("2026-01-31T23:00", "us")


def times(hours):
    return ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


def history(hours, start, end):
    return History(
        times(hours),
        np.zeros(len(hours), dtype=np.int64),
        times([start]), times([end]),
        np.zeros(1, dtype=np.int64),
        {},
    )


def test_latent_extended_gradient():
    training = history([1, 2, 3, 6], 0, 8)
    calendar = Calendar(
        components=("month",),
        regularization=.3,
        smoothing=.2,
    )

    trend = CappedLinearTrend(cap=times(4), regularization=.5)
    cuts = ChangePoint(times([2]), effect="both", regularization=.8)
    design = BaselineDesign.create(
        training.starts, training.ends, calendar,
        trend, cuts,
    )

    evaluate, _, _, _ = prepare_latent(*training[:5], 1, design=design)
    params = np.random.default_rng(7).normal(0., .2, design.size)
    rates, q, multipliers = np.array([.4]), np.array(
        [[-.3, .3], [.2, -.2]],
    ), np.array([1., 2.])

    def likelihood(x):
        return evaluate(rates, x, q, multipliers)[0]

    ll, gradients = evaluate(
        rates, params, q, multipliers,
        gradient=True,
    )
    assert ll == pytest.approx(likelihood(params), abs=1e-7)
    numerical = np.array([
        (likelihood(params + step) - likelihood(params - step)) / 2e-5
        for step in 1e-5 * np.eye(design.size)
    ])
    np.testing.assert_allclose(
        gradients[1],
        numerical,
        atol=2e-5,
        rtol=2e-5,
    )


def latent_timestamps(hours):
    return np.datetime64(
        "2024-01-01T00:00:00", "ns",
    ) + (np.asarray(hours) * 3.6e12).astype(
        "timedelta64[ns]",
    )


@pytest.mark.parametrize(
    ("calendar", "trend", "cuts", "excitation"),
    tuple(product((False, True), repeat=4)),
)
def test_identical_states_reduce_to_unmodulated_likelihood(
    calendar,
    trend,
    cuts,
    excitation,
):
    t = latent_timestamps([.2, .2, 1.3, 4.6, 5.1])
    d = np.array([0, 0, 1, 0, 1])
    a, b = latent_timestamps([0., 1., 4.]), latent_timestamps([2., 6., 5.])
    ed = np.array([0, 1, 0])
    cp = latent_timestamps([1.5, 4.5]) if cuts else None
    mask = np.array([True, False, True, True, True])
    codes = np.array([0, 1, 0, 1, 1])
    rates = np.array([.4, .6])
    p = np.array([[.3, .7], [.6, .4]])
    q = generator(np.array([[0., .4], [.2, 0.]]))
    params = np.r_[(
        np.linspace(-.3, .3, 31)
        if calendar
        else []
    ), [.5] if trend else [], [.4, -.2] if cuts else []]
    evaluate, boundaries, origin, scale = prepare_latent(
        t, d, a, b, ed, 2,
        calendar=calendar,
        trend=trend,
        changepoints=cp,
        arrival_mask=mask,
        mark_codes=(codes,),
        excitation=excitation,
    )

    def multiplier(time):
        j = 0
        effect = 0.

        if calendar:
            w, h = divmod(
                int(
                    weekly_hour_index(
                        np.array(latent_timestamps(time)),
                    )
                ),
                24,
            )
            effect += params[w] + params[7 + h]
            j = 31

        if trend:
            effect += params[j] * time / scale
            j += 1

        if cuts:
            effect += np.r_[0., params[j:]][np.searchsorted(
                cp,
                latent_timestamps(time),
                side="right",
            )]

        return np.exp(effect)

    ev = rates[d] * np.array([
        multiplier(x) for x in [.2, .2, 1.3, 4.6, 5.1]
    ])
    integral = sum(
        rates[k] * quad(
            multiplier, lo, hi,
            points=[
                x for x in [1., 1.5, 2., 3., 4., 4.5, 5.]
                if lo < x < hi
            ],
        )[0]
        for lo, hi, k in zip([0., 1., 4.], [2., 6., 5.], ed)
    )
    alpha, beta = (
        (np.array([[.1, .2], [.3, .1]]), .7)
        if excitation
        else (None, None)
    )

    if excitation:
        events, integrated, _ = excitation_terms(
            *prepare_excitation(t, d, a, b, ed), alpha, beta,
        )
        ev += events
        integral += integrated.sum()
    expected = (
        np.log(ev[mask]).sum()
        - integral
        + np.log(p[d, codes]).sum()
    )
    ll, filtered = evaluate(
        rates, params, q,
        np.ones(2),
        (np.log(np.stack([p, p])),),
        alpha, beta,
        return_states=True,
    )
    assert ll == pytest.approx(expected, abs=2e-7)
    np.testing.assert_allclose(
        filtered,
        np.tile(stationary_distribution(q), (len(boundaries), 1)),
        atol=1e-7,
    )


def test_tied_marks_update_same_hidden_state():
    t = latent_timestamps([1., 1.])
    d = np.zeros(2, dtype=int)
    evaluate, boundaries, _, _ = prepare_latent(
        t, d,
        latent_timestamps([0.]), latent_timestamps([2.]),
        np.array([0]),
        1,
        arrival_mask=np.array([True, False]),
        mark_codes=(np.array([0, 0]),))
    q = generator(np.array([[0., .5], [.5, 0.]]))
    log_marks = np.log(np.array([[[.2, .8]], [[.8, .2]]]))
    _, filtered = evaluate(
        np.array([1.]),
        np.empty(0),
        q,
        np.ones(2),
        (log_marks,),
        return_states=True,
    )
    np.testing.assert_allclose(
        filtered[np.searchsorted(boundaries, t[0])],
        np.array([.04, .64]) / .68,
    )


@pytest.mark.intensive
def test_fit_baseline_and_marks():
    t = latent_timestamps(
        [1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2],
    )
    d = np.zeros(len(t), dtype=int)
    fitted = fit_latent(
        t, d,
        latent_timestamps([0.]), latent_timestamps([20.]),
        np.array([0]),
        1,
                        mark_codes=(np.array(
                            [0, 1, 1, 1, 1, 0, 0, 1, 1, 1],
                        ),),
                        n_categories=(2,))
    assert fitted.optimization.success
    assert np.isfinite(fitted.log_likelihood)
    assert (
        fitted.log_likelihood
        <= fitted.temporal_log_likelihood + 1e-8
    )
    np.testing.assert_allclose(fitted.filtered_states.sum(axis=1), 1.)
    np.testing.assert_allclose(
        fitted.mark_probabilities[0].sum(axis=-1),
        1.,
    )
    assert np.all(np.diff(fitted.multipliers) >= 0)


@pytest.mark.intensive
@pytest.mark.parametrize("cross", (False, True))
def test_fit_with_excitation_and_batches(cross):
    t = latent_timestamps(
        [1., 1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2],
    )
    d = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    mask = np.ones(len(t), dtype=bool)
    mask[1] = False
    fitted = fit_latent(
        t, d,
        latent_timestamps([0., 0.]), latent_timestamps([20., 20.]),
        np.arange(2), 2,
                        excitation=True,
                        cross_excitation=cross,
                        arrival_mask=mask)
    assert fitted.optimization.success
    assert np.isfinite(fitted.log_likelihood)
    mean_sizes = np.array([6 / 5, 1.])
    branching = fitted.alpha / fitted.beta * mean_sizes
    radius = np.max(
        np.abs(np.linalg.eigvals(branching)),
    ) if cross else branching.max()
    assert radius < 1.
    assert np.all(fitted.terminal_excitation >= 0.)


@pytest.mark.intensive
def test_marks_not_modulated_use_empirical_mle():
    t = latent_timestamps(
        [1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2],
    )
    d = np.zeros(len(t), dtype=int)
    codes = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 1])
    fitted = fit_latent(
        t, d,
        latent_timestamps([0.]), latent_timestamps([20.]),
        np.array([0]),
        1,
                        modulate_marks=False,
                        mark_codes=(codes,),
                        n_categories=(3,))
    np.testing.assert_allclose(
        fitted.mark_probabilities[0],
        [[[.3, .7, 0.]], [[.3, .7, 0.]]],
    )
    assert (
        fitted.log_likelihood
        - fitted.temporal_log_likelihood
    ) == pytest.approx(
        3*np.log(.3) + 7*np.log(.7),
    )


@pytest.mark.intensive
def test_three_states_marks_only():
    t = latent_timestamps(
        [1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2],
    )
    d = np.zeros(len(t), dtype=int)
    codes = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 1])
    fitted = fit_latent(
        t, d,
        latent_timestamps([0.]), latent_timestamps([20.]),
        np.array([0]),
        1,
                        states=3,
                        modulate_baseline=False,
                        mark_codes=(codes,),
                        n_categories=(2,))
    assert fitted.generator.shape == (3, 3)
    np.testing.assert_array_equal(fitted.multipliers, np.ones(3))
    np.testing.assert_allclose(fitted.filtered_states.sum(axis=1), 1.)


def test_nanosecond_ties_not_collapsed():
    t = (
        latent_timestamps([0., 0.])
        + np.array([1, 2]).astype('timedelta64[ns]')
    )
    _, boundaries, _, _ = prepare_latent(
        t,
        np.array([0, 0]),
        latent_timestamps([0.]),
        latent_timestamps([1.]),
        np.array([0]),
        1,
    )
    assert len(boundaries) == 4
    assert boundaries[2] - boundaries[1] == np.timedelta64(1, 'ns')


@pytest.mark.parametrize(
    ("modulate_marks", "cross_excitation"),
    tuple(product((False, True), repeat=2)),
)
def test_latent_parameter_layout(modulate_marks, cross_excitation):
    dimensions = np.array([0, 0, 0, 1])
    totals = np.array([2, 1, 0])
    exposure = np.array([4., 2., 3.])
    codes = np.array([0, 1, 1, 0])

    (
        unpack, penalty, bounds, constraints, initialize,
    ) = prepare_latent_parameters(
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

    assert (
        len(vector)
        == len(bounds)
        == 2 + 31 + 2 + 6 + n_marks + n_excitation + 1
    )
    np.testing.assert_allclose(rates, [3 / 14, 3 / 14, 0.])
    np.testing.assert_array_equal(params, np.zeros(31))
    np.testing.assert_allclose(multipliers, [1., 2., 4.])
    np.testing.assert_allclose(q.sum(axis=1), 0.)
    np.testing.assert_allclose(np.diag(q), -1 / 24)
    np.testing.assert_allclose(
        np.exp(marks[0][:, :2]).sum(axis=-1),
        1.,
    )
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


@pytest.mark.intensive
def test_excitation_timeline_prepared_once(monkeypatch):
    origin = np.datetime64("2024-01-01T00", "h")
    timestamps = (
        origin
        + np.array([1, 2, 3, 8, 9]).astype("timedelta64[h]")
    )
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


@pytest.mark.intensive
def test_optimizer_rejects_failed_trial(monkeypatch):

    prepare = latent.prepare_latent
    minimize = latent.minimize
    failed = False

    def prepare_with_failure(*args, **kwargs):
        evaluate, boundaries, origin, scale = prepare(*args, **kwargs)

        def trial(*args, **kwargs):
            nonlocal failed

            if not failed:
                failed = True
                raise FloatingPointError("Invalid trial solution.")

            return evaluate(*args, **kwargs)

        return trial, boundaries, origin, scale

    def minimize_with_trial(objective, initial, **kwargs):
        if not failed:
            assert objective(initial)[0] == np.inf

        assert objective(np.full_like(initial, np.nan))[0] == np.inf

        return minimize(objective, initial, **kwargs)

    monkeypatch.setattr(latent, "prepare_latent", prepare_with_failure)
    monkeypatch.setattr(latent, "minimize", minimize_with_trial)
    origin = np.datetime64("2026-01-01T00:00", "m")
    timestamps = origin + np.array(
        [5, 10, 20, 50, 80, 90],
        dtype="timedelta64[m]",
    )
    fitted = latent.fit_latent(
        timestamps, np.zeros(len(timestamps), dtype=int),
        np.array([origin]),
        np.array([origin + np.timedelta64(2, "h")]),
        np.array([0]), 1,
    )

    assert failed
    assert fitted.optimization.success
    assert np.isfinite(fitted.log_likelihood)


def gradient_timestamps(hours):
    return (
        np.datetime64("2024-01-01", "ns")
        + (np.asarray(hours) * 3.6e12).astype("timedelta64[ns]")
    )


@pytest.mark.parametrize(
    ("calendar", "trend", "cross", "modulate_marks"),
    tuple(product((False, True), repeat=4)),
)
def test_composed_gradient(calendar, trend, cross, modulate_marks):
    times = gradient_timestamps([5., 1., 1., 3., 1., 4.6, .2, 2.])
    dimensions = np.array([0, 1, 0, 1, 0, 1, 0, 0])
    starts = gradient_timestamps([0., 0., 4., 1.])
    ends = gradient_timestamps([3., 6., 6., 3.])
    interval_dimensions = np.array([0, 1, 0, 2])
    mask = np.array([True, True, True, True, False, True, True, True])
    codes = (np.array(
        [0, 1, 1, 0, 2, 1, 0, 1],
    ), np.array(
        [1, 0, 0, 1, 0, 1, 1, 0],
    ))
    cuts = gradient_timestamps([2.5, 4.])
    evaluate, _, _, _ = prepare_latent(
        times, dimensions, starts, ends, interval_dimensions, 3,
        calendar=calendar,
        trend=trend,
        changepoints=cuts,
        arrival_mask=mask,
        mark_codes=codes,
        excitation=True,
    )
    totals = np.bincount(dimensions[mask], minlength=3)
    exposure = np.array([5., 6., 2.])
    (
        unpack, penalty, _, constraints, initialize, pullback,
    ) = prepare_latent_parameters(
        dimensions, totals, exposure,
        3, 31 * calendar + int(trend) + len(cuts),
        modulate_baseline=True,
        modulate_marks=modulate_marks,
        calendar=calendar,
        mark_codes=codes,
        n_categories=(4, 2),
        excitation=True,
        cross_excitation=cross,
        regularization=.7,
        mark_regularization=.5,
        return_gradient=True,
    )
    vector = initialize(3., 10., .7)
    vector += np.random.default_rng(5).uniform(.01, .08, len(vector))
    parameters = unpack(vector)
    ll, gradients = evaluate(*parameters, gradient=True)
    expected_ll, _ = evaluate(*parameters)
    assert ll == pytest.approx(expected_ll, abs=1e-7)
    analytical = pullback(vector, parameters, gradients)

    def objective(p):
        likelihood, _ = evaluate(*unpack(p), gradient=True)

        return -likelihood + penalty(p)

    numerical = np.empty_like(vector)

    for i in range(len(vector)):
        step = np.zeros_like(vector)
        step[i] = 1e-5
        numerical[i] = ((
            objective(vector + step)
            - objective(vector - step)
        )) / 2e-5

    np.testing.assert_allclose(
        analytical,
        numerical,
        rtol=1e-4,
        atol=1e-6,
    )

    if cross:
        constraint = constraints[0]
        expected = np.empty_like(vector)

        for i in range(len(vector)):
            step = np.zeros_like(vector)
            step[i] = 1e-5
            expected[i] = (constraint["fun"](
                vector + step,
            ) - constraint["fun"](
                vector - step,
            )) / 2e-5

        np.testing.assert_allclose(
            constraint["jac"](vector),
            expected,
            atol=1e-7,
        )
