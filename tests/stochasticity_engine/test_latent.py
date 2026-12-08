from itertools import product

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from stochasticity_engine.inference.latent import fit_latent, prepare_latent
from stochasticity_engine.mechanisms.excitation import (
    excitation_terms,
    prepare_excitation,
)
from stochasticity_engine.mechanisms.latent_state import (
    filter_states,
    generator,
    stationary_distribution,
)
from stochasticity_engine.mechanisms.periodicity import weekly_hour_index


def timestamps(hours):
    return np.datetime64("2024-01-01T00:00:00", "ns") + (np.asarray(hours) * 3.6e12).astype("timedelta64[ns]")


def test_generator_and_stationarity():
    q = generator(np.array([[0., 2., 1.], [3., 0., 4.], [1., 2., 0.]]))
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
    emissions = np.log(np.array([[.2, 1.], [.8, .3], [1., 1.], [.3, 2.]]))
    mass = p * np.exp(emissions[0])
    for dt, h, emission in zip(durations, hazards, emissions[1:]):
        mass = mass @ expm((q - np.diag(h)) * dt) * np.exp(emission)
    ll, filtered = filter_states(q, p, durations, hazards, emissions, return_states=True)
    assert ll == pytest.approx(np.log(mass.sum()))
    np.testing.assert_allclose(filtered[-1], mass / mass.sum())
    np.testing.assert_allclose(filtered.sum(axis=1), 1.)


def test_absence_propagates_without_survival_penalty():
    q = generator(np.array([[0., .4], [.2, 0.]]))
    p = np.array([1., 0.])
    ll, terminal = filter_states(q, p, np.array([5.]), np.zeros((1, 2)), np.zeros((2, 2)))
    assert ll == pytest.approx(0., abs=1e-12)
    np.testing.assert_allclose(terminal, p @ expm(q * 5.))


def test_long_exposure_no_underflow():
    q = generator(np.array([[0., .4], [.2, 0.]]))
    p = stationary_distribution(q)
    h = np.array([[1., 2.]])
    ll, terminal = filter_states(q, p, np.array([10000.]), h, np.zeros((2, 2)))
    assert np.isfinite(ll) and ll < -10000
    assert terminal.sum() == pytest.approx(1.)


@pytest.mark.parametrize("slope", [-.4, .25])
def test_trend_filter_against_unnormalized_ode(slope):
    q = generator(np.array([[0., .4], [.2, 0.]]))
    p = np.array([.6, .4])
    hazard = np.array([.3, 1.5])
    dt = 3.
    result = solve_ivp(lambda t, mass: mass @ (q - np.diag(hazard * np.exp(slope*t))),
                       (0., dt), p, rtol=1e-11, atol=1e-13)
    mass = result.y[:, -1]
    ll, terminal = filter_states(q, p, np.array([dt]), hazard[None], np.zeros((2, 2)), slope=slope)
    assert ll == pytest.approx(np.log(mass.sum()), abs=1e-7)
    np.testing.assert_allclose(terminal, mass / mass.sum(), atol=1e-7)


@pytest.mark.parametrize(("calendar", "trend", "cuts", "excitation"), tuple(product((False, True), repeat=4)))
def test_identical_states_reduce_to_unmodulated_likelihood(calendar, trend, cuts, excitation):
    from scipy.integrate import quad
    t = timestamps([.2, .2, 1.3, 4.6, 5.1])
    d = np.array([0, 0, 1, 0, 1])
    a, b = timestamps([0., 1., 4.]), timestamps([2., 6., 5.])
    ed = np.array([0, 1, 0])
    cp = timestamps([1.5, 4.5]) if cuts else None
    mask = np.array([True, False, True, True, True])
    codes = np.array([0, 1, 0, 1, 1])
    rates = np.array([.4, .6])
    p = np.array([[.3, .7], [.6, .4]])
    q = generator(np.array([[0., .4], [.2, 0.]]))
    params = np.r_[np.linspace(-.3, .3, 31) if calendar else [], [.5] if trend else [], [.4, -.2] if cuts else []]
    evaluate, boundaries, origin, scale = prepare_latent(t, d, a, b, ed, 2, calendar=calendar, trend=trend,
        changepoints=cp, arrival_mask=mask, mark_codes=(codes,), excitation=excitation)
    def multiplier(time):
        j = 0
        effect = 0.
        if calendar:
            w, h = divmod(int(weekly_hour_index(np.array(timestamps(time)))), 24)
            effect += params[w] + params[7+h]
            j = 31
        if trend:
            effect += params[j] * time / scale
            j += 1
        if cuts:
            effect += np.r_[0., params[j:]][np.searchsorted(cp, timestamps(time), side="right")]
        return np.exp(effect)
    ev = rates[d] * np.array([multiplier(x) for x in [.2, .2, 1.3, 4.6, 5.1]])
    integral = sum(rates[k] * quad(multiplier, lo, hi, points=[x for x in [1., 1.5, 2., 3., 4., 4.5, 5.] if lo < x < hi])[0]
                   for lo, hi, k in zip([0., 1., 4.], [2., 6., 5.], ed))
    alpha, beta = (np.array([[.1, .2], [.3, .1]]), .7) if excitation else (None, None)
    if excitation:
        events, integrated, _ = excitation_terms(*prepare_excitation(t, d, a, b, ed), alpha, beta)
        ev += events
        integral += integrated.sum()
    expected = np.log(ev[mask]).sum() - integral + np.log(p[d, codes]).sum()
    ll, filtered = evaluate(rates, params, q, np.ones(2), (np.log(np.stack([p, p])),), alpha, beta, return_states=True)
    assert ll == pytest.approx(expected, abs=2e-7)
    np.testing.assert_allclose(filtered, np.tile(stationary_distribution(q), (len(boundaries), 1)), atol=1e-7)


def test_tied_marks_update_same_hidden_state():
    t = timestamps([1., 1.])
    d = np.zeros(2, dtype=int)
    evaluate, boundaries, _, _ = prepare_latent(t, d, timestamps([0.]), timestamps([2.]), np.array([0]), 1,
        arrival_mask=np.array([True, False]), mark_codes=(np.array([0, 0]),))
    q = generator(np.array([[0., .5], [.5, 0.]]))
    log_marks = np.log(np.array([[[.2, .8]], [[.8, .2]]]))
    _, filtered = evaluate(np.array([1.]), np.empty(0), q, np.ones(2), (log_marks,), return_states=True)
    np.testing.assert_allclose(filtered[np.searchsorted(boundaries, t[0])], np.array([.04, .64]) / .68)


def test_fit_baseline_and_marks():
    t = timestamps([1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2])
    d = np.zeros(len(t), dtype=int)
    fitted = fit_latent(t, d, timestamps([0.]), timestamps([20.]), np.array([0]), 1,
                        mark_codes=(np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 1]),), n_categories=(2,))
    assert fitted.optimization.success
    assert np.isfinite(fitted.log_likelihood)
    assert fitted.log_likelihood <= fitted.temporal_log_likelihood + 1e-8
    np.testing.assert_allclose(fitted.filtered_states.sum(axis=1), 1.)
    np.testing.assert_allclose(fitted.mark_probabilities[0].sum(axis=-1), 1.)
    assert np.all(np.diff(fitted.multipliers) >= 0)


def test_reducible_generator_long_interval():
    q = np.zeros((2, 2))
    ll, terminal = filter_states(q, np.array([0., 1.]), np.array([2000.]), np.array([[1., 2.]]), np.zeros((2, 2)))
    assert ll == pytest.approx(-4000.)
    np.testing.assert_array_equal(terminal, [0., 1.])


@pytest.mark.parametrize("cross", (False, True))
def test_fit_with_excitation_and_batches(cross):
    t = timestamps([1., 1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2])
    d = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    mask = np.ones(len(t), dtype=bool)
    mask[1] = False
    fitted = fit_latent(t, d, timestamps([0., 0.]), timestamps([20., 20.]), np.arange(2), 2,
                        excitation=True, cross_excitation=cross, arrival_mask=mask)
    assert fitted.optimization.success
    assert np.isfinite(fitted.log_likelihood)
    mean_sizes = np.array([6 / 5, 1.])
    branching = fitted.alpha / fitted.beta * mean_sizes
    radius = np.max(np.abs(np.linalg.eigvals(branching))) if cross else branching.max()
    assert radius < 1.
    assert np.all(fitted.terminal_excitation >= 0.)


def test_marks_not_modulated_use_empirical_mle():
    t = timestamps([1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2])
    d = np.zeros(len(t), dtype=int)
    codes = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 1])
    fitted = fit_latent(t, d, timestamps([0.]), timestamps([20.]), np.array([0]), 1,
                        modulate_marks=False, mark_codes=(codes,), n_categories=(3,))
    np.testing.assert_allclose(fitted.mark_probabilities[0], [[[.3, .7, 0.]], [[.3, .7, 0.]]])
    assert fitted.log_likelihood - fitted.temporal_log_likelihood == pytest.approx(3*np.log(.3) + 7*np.log(.7))


def test_three_states_marks_only():
    t = timestamps([1., 2., 2.1, 2.2, 2.5, 12., 18., 19., 19.1, 19.2])
    d = np.zeros(len(t), dtype=int)
    codes = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 1])
    fitted = fit_latent(t, d, timestamps([0.]), timestamps([20.]), np.array([0]), 1,
                        states=3, modulate_baseline=False, mark_codes=(codes,), n_categories=(2,))
    assert fitted.generator.shape == (3, 3)
    np.testing.assert_array_equal(fitted.multipliers, np.ones(3))
    np.testing.assert_allclose(fitted.filtered_states.sum(axis=1), 1.)


def test_nanosecond_ties_not_collapsed():
    t = timestamps([0., 0.]) + np.array([1, 2]).astype('timedelta64[ns]')
    _, boundaries, _, _ = prepare_latent(t, np.array([0, 0]), timestamps([0.]), timestamps([1.]), np.array([0]), 1)
    assert len(boundaries) == 4
    assert boundaries[2] - boundaries[1] == np.timedelta64(1, 'ns')
