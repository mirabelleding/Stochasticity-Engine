from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import log_softmax

from stochasticity_engine.core.parameters import parameter_blocks
from stochasticity_engine.inference.branching import (
    BRANCHING_LIMIT,
    mean_batch_sizes,
    spectral_radius,
    spectral_radius_gradient,
)
from stochasticity_engine.mechanisms.baseline_design import BaselineDesign
from stochasticity_engine.mechanisms.latent_state import generator
from stochasticity_engine.mechanisms.marks import fit_categorical


def _prepare_marks(
    mark_codes: Sequence[np.ndarray],
    n_categories: Sequence[int],
    event_dimensions: np.ndarray,
    active: np.ndarray,
    states: int,
    modulate_marks: bool,
    mark_smoothing: float = 0.,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    n_dimensions = len(active)
    n_active = int(active.sum())
    references, fixed = [], []

    for codes, k in zip(mark_codes, n_categories):
        if modulate_marks:
            counts = np.bincount(
                event_dimensions * k + codes,
                minlength=n_dimensions * k,
            ).reshape(n_dimensions, k)[active] + .5

            references.append(
                np.broadcast_to(
                    np.log(counts[:, :-1] / counts[:, -1:]),
                    (states, n_active, k - 1),
                )
            )
        else:
            probabilities, _ = fit_categorical(
                codes, event_dimensions, n_dimensions, k,
                smoothing=mark_smoothing,
            )

            with np.errstate(divide="ignore"):
                fixed.append(
                    np.broadcast_to(
                        np.log(probabilities),
                        (states, n_dimensions, k),
                    )
                )

    return references, fixed


def _unpack_marks(
    vector: np.ndarray,
    references: Sequence[np.ndarray],
    n_categories: Sequence[int],
    active: np.ndarray,
) -> tuple[np.ndarray, ...]:
    probabilities = []
    cursor = 0

    for reference, k in zip(references, n_categories):
        logits = vector[
            cursor:cursor + reference.size
        ].reshape(reference.shape)
        cursor += reference.size

        log_probs = log_softmax(
            np.concatenate(
                (logits, np.zeros((*logits.shape[:-1], 1))),
                axis=-1,
            ),
            axis=-1,
        )
        full = np.full((reference.shape[0], len(active), k), -np.inf)
        full[:, active] = log_probs
        probabilities.append(full)

    return tuple(probabilities)


def _initial_marks(references: Sequence[np.ndarray]) -> np.ndarray:
    if not references:
        return np.empty(0)

    states = references[0].shape[0]
    tilt = .2 * np.linspace(-1., 1., states)[:, None, None]

    return np.concatenate([
        (reference + tilt).ravel()
        for reference in references
    ])


def prepare_latent_parameters(
    event_dimensions: np.ndarray,
    totals: np.ndarray,
    exposure: np.ndarray,
    states: int,
    n_mechanisms: int,
    *,
    modulate_baseline: bool,
    modulate_marks: bool,
    calendar: bool,
    mark_codes: Sequence[np.ndarray],
    n_categories: Sequence[int],
    excitation: bool,
    cross_excitation: bool,
    regularization: float,
    mark_regularization: float,
    return_gradient: bool = False,
    mark_smoothing: float = 0.,
    batch_mean_sizes: np.ndarray | None = None,
    design: BaselineDesign | None = None,
):
    active = totals > 0
    empirical = totals[active] / exposure[active]
    n_active = int(active.sum())
    n_dimensions = len(totals)
    off_diagonal = ~np.eye(states, dtype=bool)
    n_contrasts = (
        states - 1
        if modulate_baseline
        else 0
    )
    n_transitions = states * (states - 1)

    references, fixed_marks = _prepare_marks(
        mark_codes, n_categories, event_dimensions,
        active, states, modulate_marks,
        mark_smoothing=mark_smoothing,
    )
    mark_reference = (
        np.concatenate([r.ravel() for r in references])
        if references
        else np.empty(0)
    )

    enabled = (
        active[:, None] & active[None, :]
        if cross_excitation
        else active
    )
    mean_sizes = (
        mean_batch_sizes(event_dimensions, totals)
        if batch_mean_sizes is None
        else batch_mean_sizes
    )
    n_excitation = int(enabled.sum()) if excitation else 0

    baseline, mechanisms, contrast, transition, marks, branching, decay = (
        parameter_blocks(
            n_active, n_mechanisms, n_contrasts, n_transitions,
            mark_reference.size, n_excitation, int(excitation),
        )
    )

    def unpack(vector: np.ndarray):
        rates = np.zeros(n_dimensions)
        rates[active] = empirical * np.exp(vector[baseline])
        params = vector[mechanisms]
        multipliers = (
            np.exp(np.r_[0., vector[contrast]])
            if modulate_baseline
            else np.ones(states)
        )

        transitions = np.zeros((states, states))
        transitions[off_diagonal] = np.exp(vector[transition])
        q = generator(transitions)
        log_marks = (
            _unpack_marks(vector[marks], references, n_categories, active)
            if modulate_marks
            else tuple(fixed_marks)
        )

        if excitation:
            matrix = np.zeros(enabled.shape)
            matrix[enabled] = vector[branching]
            beta = float(np.exp(vector[decay][0]))
            alpha = beta * matrix

        else:
            alpha = beta = None

        return rates, params, q, multipliers, log_marks, alpha, beta

    def penalty(vector: np.ndarray) -> float:
        mechanism_penalty = (
            design.penalty(vector[mechanisms])[0] if design is not None
            else regularization / 2 * np.sum(vector[mechanisms][:31]**2) if calendar
            else 0.
        )
        return float(
            mechanism_penalty
            + mark_regularization / 2
            * np.sum((vector[marks] - mark_reference)**2)
        )

    bounds = (
        [(-30., 20.)] * n_active
        + [(-20., 20.)] * n_mechanisms
        + [(0., np.log(1000.))] * n_contrasts
        + [(np.log(1 / 8760), 0.)] * n_transitions
        + [(-30., 30.)] * mark_reference.size
    )

    if excitation:
        bounds += (
            [(0., None)] * n_excitation
            if cross_excitation
            else [(0., BRANCHING_LIMIT / m) for m in mean_sizes[active]]
        )
        bounds += [(np.log(1 / 8760), np.log(3600.))]

    def stability(vector: np.ndarray) -> float:
        matrix = np.zeros(enabled.shape)
        matrix[enabled] = vector[branching]
        return BRANCHING_LIMIT - spectral_radius(matrix * mean_sizes)

    def stability_gradient(vector: np.ndarray) -> np.ndarray:
        matrix = np.zeros(enabled.shape)
        matrix[enabled] = vector[branching]
        gradient = np.zeros_like(vector)
        gradient[branching] = (
            -spectral_radius_gradient(matrix * mean_sizes) * mean_sizes
        )[enabled]

        return gradient

    constraints = (
        ({"type": "ineq", "fun": stability, "jac": stability_gradient},)
        if cross_excitation
        else ()
    )
    initial_marks = _initial_marks(references)

    def initialize(contrast: float, dwell: float, decay: float) -> np.ndarray:
        contrasts = (
            np.linspace(0., np.log(contrast), states)[1:]
            if modulate_baseline
            else np.empty(0)
        )
        initial = np.r_[
            np.full(
                n_active,
                -np.log(np.exp(np.r_[0., contrasts]).mean()),
            ),
            np.zeros(n_mechanisms),
            contrasts,
            np.full(
                n_transitions,
                np.log(1 / (dwell * (states - 1))),
            ),
            initial_marks,
        ]

        if excitation:
            matrix = (
                (
                    enabled * (0.1 / n_active)
                    if cross_excitation
                    else enabled * .1
                )
                / mean_sizes
            )
            initial = np.r_[initial, matrix[enabled], np.log(decay)]

        return initial

    def pullback(
        vector: np.ndarray,
        parameters: tuple, gradients: tuple,
    ) -> np.ndarray:
        rates, params, q, multipliers, log_marks, alpha, beta = parameters
        dr, dp, dq, dc, dm, da, db = gradients
        gradient = np.zeros_like(vector)
        gradient[baseline] = -dr[active] * rates[active]
        gradient[mechanisms] = -dp

        if design is not None:
            gradient[mechanisms] += design.penalty(params)[1]

        elif calendar:
            gradient[mechanisms][:31] += regularization * params[:31]

        if modulate_baseline:
            gradient[contrast] = -dc[1:] * multipliers[1:]

        gradient[transition] = -(
            (dq - np.diag(dq)[:, None]) * q
        )[off_diagonal]

        if modulate_marks:
            cursor = marks.start

            for counts, probabilities in zip(dm, log_marks):
                counts = counts[:, active]
                probabilities = np.exp(probabilities[:, active])
                logits = (
                    counts - counts.sum(axis=-1, keepdims=True) * probabilities
                )[..., :-1]
                gradient[cursor:cursor + logits.size] = -logits.ravel()
                cursor += logits.size

            gradient[marks] += mark_regularization * (
                vector[marks] - mark_reference
            )

        if excitation:
            gradient[branching] = -beta * da[enabled]
            gradient[decay] = -(db + np.sum(da * alpha))

        return gradient

    if return_gradient:
        return unpack, penalty, bounds, constraints, initialize, pullback

    return unpack, penalty, bounds, constraints, initialize
