from itertools import product

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from stochasticity_engine.mechanisms.latent_state import (
    filter_states,
    generator,
)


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
        rtol=1e-11, atol=1e-13,
    ).y[:, -1]
    expected = (
        np.log(reference.sum())
        - common * np.expm1(2 * slope) / slope
    )
    likelihood, states = filter_states(
        q, initial, durations, hazards,
        np.zeros((3, 2)),
        slope=slope, return_states=True,
    )

    assert likelihood == pytest.approx(expected, rel=1e-10, abs=1e-8)
    np.testing.assert_allclose(
        states[-1], reference / reference.sum(), atol=1e-8,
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
        rtol=1e-11, atol=1e-13,
    ).y[:, -1]
    expected = np.log(reference.sum()) - 100. * np.expm1(slope) / slope
    likelihood, states = filter_states(
        q, initial, np.array([1.]), hazard[None],
        np.zeros((2, 2)), slope=slope,
    )

    assert likelihood == pytest.approx(expected, abs=1e-8)
    np.testing.assert_allclose(
        states, reference / reference.sum(), atol=1e-8,
    )


def test_invalid_solver_output_rejected(monkeypatch):
    from types import SimpleNamespace

    from stochasticity_engine.mechanisms import latent_state

    monkeypatch.setattr(
        latent_state, "solve_ivp",
        lambda *args, **kwargs: SimpleNamespace(
            success=True,
            y=np.array([[np.nan], [np.nan], [np.nan]]),
        ),
    )

    with pytest.raises(FloatingPointError, match="Invalid latent-state ODE solution"):
        filter_states(
            generator(np.array([[0., .1], [.2, 0.]])),
            np.array([.6, .4]), np.array([1., 1.]),
            np.array([[1., 2.], [1., 2.]]),
            np.zeros((3, 2)), slope=.1,
        )


def test_optimizer_rejects_failed_trial(monkeypatch):
    from stochasticity_engine.inference import latent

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
        np.array([origin]), np.array([origin + np.timedelta64(2, "h")]),
        np.array([0]), 1,
    )

    assert failed
    assert fitted.optimization.success
    assert np.isfinite(fitted.log_likelihood)
