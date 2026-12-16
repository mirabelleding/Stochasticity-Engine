from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple, TypeAlias

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.special import log_softmax

from stochasticity_engine.core._types import (
    ExcitationTimeline,
    LatentEvaluator,
    LatentGradients,
    LatentParameters,
)
from stochasticity_engine.core.errors import ConvergenceError
from stochasticity_engine.mechanisms.baseline import (
    BaselineDesign,
    parameter_slices,
)
from stochasticity_engine.mechanisms.batch import mean_batch_sizes
from stochasticity_engine.mechanisms.changepoints import changepoint_index
from stochasticity_engine.mechanisms.computation import (
    exposure_rates,
    parameter_blocks,
    spectral_radius,
    spectral_radius_gradient,
)
from stochasticity_engine.mechanisms.excitation import (
    BRANCHING_LIMIT,
    excitation_gradient,
    excitation_terms,
    prepare_excitation,
)
from stochasticity_engine.mechanisms.latent import (
    FilterGradient,
    filter_gradient,
    filter_states,
    generator,
    stationary_distribution,
)
from stochasticity_engine.mechanisms.marks import fit_categorical
from stochasticity_engine.mechanisms.periodicity import weekly_hour_index
from stochasticity_engine.mechanisms.trend import elapsed_hours

LatentUnpack: TypeAlias = Callable[[np.ndarray], LatentParameters]
LatentPenalty: TypeAlias = Callable[[np.ndarray], float]
LatentBounds: TypeAlias = list[tuple[float, float | None]]
LatentConstraints: TypeAlias = tuple[
    dict[str, str | Callable[[np.ndarray], float | np.ndarray]], ...,
]
LatentInitialize: TypeAlias = Callable[[float, float, float], np.ndarray]
LatentPullback: TypeAlias = Callable[
    [np.ndarray, LatentParameters, LatentGradients], np.ndarray,
]
LatentSetup: TypeAlias = tuple[
    LatentUnpack, LatentPenalty, LatentBounds,
    LatentConstraints, LatentInitialize,
]
LatentSetupWithGradient: TypeAlias = tuple[
    LatentUnpack, LatentPenalty, LatentBounds,
    LatentConstraints, LatentInitialize, LatentPullback,
]


class LatentFit(NamedTuple):
    """
    Fitted parameters and filtered history for a latent-state process.

    Attributes
    ----------
    rates : numpy.ndarray
        Reference arrival intensities per hour in dimension order.
    params : numpy.ndarray
        Deterministic baseline coefficients in the fitted basis order.
    generator : numpy.ndarray
        CTMC generator matrix with source-state rows and target-state columns,
        expressed per hour.
    multipliers : numpy.ndarray
        Baseline intensity multipliers in latent-state order.
    mark_probabilities : tuple of numpy.ndarray
        Categorical probabilities for each mark, with state, dimension and
        category axes.
    alpha : numpy.ndarray or None
        Excitation amplitude vector or target-by-source matrix, if enabled.
    beta : float or None
        Shared excitation decay rate per hour, if enabled.
    terminal_excitation : numpy.ndarray or None
        Excitation at the training observation endpoint, if enabled.
    log_likelihood : float
        Unpenalized joint temporal-mark log-likelihood.
    temporal_log_likelihood : float
        Unpenalized temporal log-likelihood with mark emissions marginalized.
    timestamps : numpy.ndarray
        Timestamps associated with the retained filtered probabilities.
    filtered_states : numpy.ndarray
        Filtered latent-state probabilities in timestamp-by-state order.
    origin : numpy.datetime64
        Training temporal origin.
    trend_scale_hours : float
        Training observation span used to normalize elapsed time.
    optimization : scipy.optimize.OptimizeResult
        Numerical optimization diagnostics.
    """

    rates: np.ndarray
    params: np.ndarray
    generator: np.ndarray
    multipliers: np.ndarray
    mark_probabilities: tuple[np.ndarray, ...]
    alpha: np.ndarray | None
    beta: float | None
    terminal_excitation: np.ndarray | None
    log_likelihood: float
    temporal_log_likelihood: float
    timestamps: np.ndarray
    filtered_states: np.ndarray
    origin: np.datetime64
    trend_scale_hours: float
    optimization: OptimizeResult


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

        # Fix the final category logit at zero to remove
        # the additive non-identifiability of softmax.
        log_probs = log_softmax(
            np.concatenate(
                (logits, np.zeros((*logits.shape[:-1], 1))),
                axis=-1,
            ),
            axis=-1,
        )
        full = np.full(
            (reference.shape[0], len(active), k),
            -np.inf,
        )
        full[:, active] = log_probs
        probabilities.append(full)

    return tuple(probabilities)


def _initial_marks(references: Sequence[np.ndarray]) -> np.ndarray:
    if not references:
        return np.empty(0)

    states = references[0].shape[0]

    # Break symmetry between initially identical latent mark distributions.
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
) -> LatentSetup | LatentSetupWithGradient:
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

    def unpack(vector: np.ndarray) -> LatentParameters:
        rates = np.zeros(n_dimensions)
        rates[active] = empirical * np.exp(vector[baseline])
        params = vector[mechanisms]
        # Anchor the first state multiplier at one to identify
        # the reference intensity separately from latent contrasts.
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
            design.penalty(vector[mechanisms])[0]
            if design is not None
            else regularization / 2 * np.sum(vector[mechanisms][:31]**2)
            if calendar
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
        parameters: LatentParameters,
        gradients: LatentGradients,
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

        # Each log-transition rate changes both Q_ij and Q_ii
        # because generator rows must sum to zero.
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


def _boundaries(
    timestamps: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    calendar: bool,
    changepoints: np.ndarray | None,
) -> np.ndarray:
    boundaries = np.unique(
        np.concatenate((timestamps, starts, ends))
    )

    if changepoints is not None:
        cuts = changepoints[
            (changepoints > boundaries[0]) &
            (changepoints < boundaries[-1])
        ]
        boundaries = np.union1d(boundaries, cuts)

    if calendar:
        # Only subdivide exposed spans; no calendar effect during complete absence.
        edges = np.unique(
            np.concatenate((starts, ends))
        )

        changes = np.bincount(
            np.searchsorted(edges, starts),
            minlength=len(edges),
        )
        changes -= np.bincount(
            np.searchsorted(edges, ends),
            minlength=len(edges),
        )

        active = np.cumsum(changes)[:-1] > 0
        begin = (
            edges[:-1][active].astype("datetime64[h]")
            + np.timedelta64(1, "h")
        )
        finish = edges[1:][active].astype("datetime64[h]")
        hours = [
            np.arange(a, b + np.timedelta64(1, "h"))
            for a, b in zip(begin, finish)
        ]

        if hours:
            boundaries = np.union1d(
                boundaries,
                np.concatenate(hours),
            )

    return boundaries


def prepare_latent(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    n_dimensions: int,
    *,
    calendar: bool = False,
    trend: bool = False,
    changepoints: np.ndarray | None = None,
    arrival_mask: np.ndarray | None = None,
    mark_codes: Sequence[np.ndarray] = (),
    excitation: bool = False,
    timeline: ExcitationTimeline | None = None,
    design: BaselineDesign | None = None,
) -> tuple[LatentEvaluator, np.ndarray, np.datetime64, float]:
    boundaries = _boundaries(
        timestamps, starts, ends,
        calendar if design is None else False, changepoints,
    )

    if design is not None:
        left, right, _ = design.segments(starts, ends, interval_dimensions)
        boundaries = np.union1d(boundaries, np.r_[left, right])

    origin = boundaries[0] if design is None else design.origin
    scale = (
        float(elapsed_hours(boundaries[-1], origin))
        if trend
        else 1.
    ) if design is None else design.scale

    durations = (
        np.diff(boundaries)
        / np.timedelta64(1, "h")
    )

    times = (
        elapsed_hours(boundaries, origin) / scale
        if trend
        else None
    )

    arrivals = (
        np.arange(len(timestamps))
        if arrival_mask is None
        else np.flatnonzero(arrival_mask)
    )

    event_rows = np.searchsorted(boundaries, timestamps)
    arrival_rows, arrival_dims = (
        event_rows[arrivals],
        event_dimensions[arrivals],
    )

    start_rows = np.searchsorted(boundaries, starts)
    end_rows = np.searchsorted(boundaries, ends)

    # Exposure groups store active dimensions only when the active set changes.
    changes = np.unique(
        np.r_[0, start_rows, end_rows,
              len(boundaries) - 1]
    )

    start_groups = np.searchsorted(changes, start_rows)
    end_groups = np.searchsorted(changes, end_rows)
    groups = np.searchsorted(
        changes,
        np.arange(len(durations)),
        side="right"
    ) - 1

    # Sparse boundary updates, then sum active rates without subtracting large rates.
    order = np.argsort(
        np.r_[start_groups, end_groups],
        kind="stable",
    )

    group_rows = np.r_[start_groups, end_groups][order]
    offsets = np.searchsorted(
        group_rows,
        np.arange(len(changes) + 1),
    )
    dims = np.tile(interval_dimensions, 2)[order]
    updates = np.r_[
        np.ones(len(starts), dtype=np.int64),
        -np.ones(len(ends), dtype=np.int64)
    ][order]

    cal, tr, cp = parameter_slices(
        calendar, trend, 0
        if changepoints is None
        else len(changepoints)
    )

    if design is not None:
        values, slopes = design.matrices(boundaries)
        coverage = (
            np.bincount(start_rows, minlength=len(boundaries))
            - np.bincount(end_rows, minlength=len(boundaries))
        )
        exposed = np.cumsum(coverage)[:-1] > 0

    else:
        if calendar:
            weekdays, hours = np.divmod(weekly_hour_index(boundaries), 24)

        if cp.start != cp.stop:
            regimes = changepoint_index(boundaries, changepoints)

    if excitation and timeline is None:
        timeline = prepare_excitation(
            timestamps, event_dimensions,
            starts, ends, interval_dimensions,
        )

    def differentiate(
        result: FilterGradient,
        rates: np.ndarray,
        params: np.ndarray,
        multipliers: np.ndarray,
        baseline: np.ndarray,
        total_rates: np.ndarray,
        hazards: np.ndarray,
        intensity: np.ndarray,
        log_marks: Sequence[np.ndarray],
        alpha: np.ndarray | None,
        beta: float | None,
    ) -> LatentGradients:
        hazard_gradient = result.hazards
        posterior = result.emissions
        event_gradient = posterior[arrival_rows] / intensity
        group_gradient = np.bincount(
            groups,
            weights=(hazard_gradient @ multipliers) * baseline[:-1],
            minlength=len(total_rates),
        )

        cumulative = np.r_[0., np.cumsum(group_gradient)]
        rate_gradient = np.bincount(
            interval_dimensions,
            weights=cumulative[end_groups] - cumulative[start_groups],
            minlength=n_dimensions,
        )

        rate_gradient += np.bincount(
            arrival_dims,
            weights=(event_gradient @ multipliers) * baseline[arrival_rows],
            minlength=n_dimensions,
        )

        multiplier_gradient = (
            hazard_gradient.T @ (total_rates[groups] * baseline[:-1])
            + event_gradient.T @ (
                rates[arrival_dims] * baseline[arrival_rows]
            )
        )

        log_gradient = np.zeros(len(boundaries))
        log_gradient[:-1] = np.sum(
            hazard_gradient * hazards,
            axis=1,
        )

        np.add.at(
            log_gradient, arrival_rows,
            (event_gradient @ multipliers)
            * rates[arrival_dims] * baseline[arrival_rows],
        )

        parameter_gradient = np.zeros_like(params)

        if design is not None:
            parameter_gradient = (
                values.T @ log_gradient
                + slopes[:-1].T @ result.slope
            )

        else:
            if calendar:
                parameter_gradient[cal] = np.r_[
                    np.bincount(weekdays, weights=log_gradient, minlength=7),
                    np.bincount(hours, weights=log_gradient, minlength=24),
                ]

            if trend:
                parameter_gradient[tr] = (
                    log_gradient @ times + result.slope / scale
                )

            if cp.start != cp.stop:
                parameter_gradient[cp] = np.bincount(
                    regimes,
                    weights=log_gradient,
                    minlength=cp.stop - cp.start + 1,
                )[1:]

        mark_gradients = []

        for codes, log_probabilities in zip(mark_codes, log_marks):
            counts = np.zeros_like(log_probabilities)
            np.add.at(
                counts.transpose(1, 2, 0),
                (event_dimensions, codes), posterior[event_rows],
            )
            mark_gradients.append(counts)

        amplitude_gradient = decay_gradient = None

        if timeline is not None:
            event_weights = np.zeros(len(timestamps))
            event_weights[arrivals] = event_gradient.sum(axis=1)

            amplitude_gradient, decay_gradient = excitation_gradient(
                *timeline, alpha, beta, event_weights,
            )
            amplitude_gradient = -amplitude_gradient
            decay_gradient = -decay_gradient

        return (
            rate_gradient, parameter_gradient, result.generator,
            multiplier_gradient, tuple(mark_gradients),
            amplitude_gradient, decay_gradient,
        )

    def evaluate(
        rates: np.ndarray,
        params: np.ndarray,
        q: np.ndarray,
        multipliers: np.ndarray,
        log_marks: Sequence[np.ndarray] = (),
        alpha: np.ndarray | None = None,
        beta: float | None = None,
        *,
        return_states: bool = False,
        gradient: bool = False,
    ) -> tuple[float, np.ndarray | LatentGradients]:
        if design is not None:
            log_multiplier = values @ params
            slope = slopes[:-1] @ params
            # No baseline hazard during unexposed gaps; avoid spurious trend propagation.
            slope[~exposed] = 0.

        else:
            log_multiplier = np.zeros(len(boundaries))

            if calendar:
                log_multiplier += params[cal][weekdays] + params[cal][7 + hours]

            if trend:
                log_multiplier += params[tr][0] * times

            if cp.start != cp.stop:
                log_multiplier += np.r_[0., params[cp]][regimes]
            slope = float(params[tr][0] / scale) if trend else 0.

        total_rates = exposure_rates(rates, offsets, dims, updates)

        baseline = np.exp(log_multiplier)
        hazards = (
            (
                total_rates[groups]
                * baseline[:-1]
            )[:, None]
            * multipliers
        )

        intensity = (
            (
                rates[arrival_dims]
                * baseline[arrival_rows]
            )[:, None]
            * multipliers
        )
        integrated = 0.

        if timeline is not None:
            events, integral, _ = excitation_terms(*timeline, alpha, beta)
            intensity += events[arrivals, None]
            integrated = integral.sum()

        emissions = np.zeros((len(boundaries), len(q)))

        with np.errstate(divide="ignore"):
            np.add.at(
                emissions,
                arrival_rows,
                np.log(intensity),
            )

        for codes, log_probabilities in zip(mark_codes, log_marks):
            # Every occurrence contributes a mark emission, including nonrepresentative
            # batch members.
            np.add.at(
                emissions, event_rows,
                log_probabilities[:, event_dimensions, codes].T
            )

        if gradient:
            result = filter_gradient(
                q, durations, hazards, emissions,
                slope=slope,
                trend=trend if design is None else design.varying,
            )
            derivatives = differentiate(
                result, rates, params, multipliers,
                baseline, total_rates, hazards, intensity,
                log_marks, alpha, beta,
            )

            return result.log_likelihood - integrated, derivatives

        likelihood, states = filter_states(
            q, stationary_distribution(q),
            durations, hazards, emissions,
            slope=slope,
            return_states=return_states,
        )
        # State-independent excitation survival is a common scalar factor.
        return likelihood - integrated, states

    return evaluate, boundaries, origin, scale


def fit_latent(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    n_dimensions: int,
    *,
    states: int = 2,
    modulate_baseline: bool = True,
    modulate_marks: bool = True,
    calendar: bool = False,
    trend: bool = False,
    changepoints: np.ndarray | None = None,
    arrival_mask: np.ndarray | None = None,
    mark_codes: Sequence[np.ndarray] = (),
    n_categories: Sequence[int] = (),
    excitation: bool = False,
    cross_excitation: bool = False,
    regularization: float = 1.,
    mark_regularization: float = 1.,
    mark_smoothing: float = 0.,
    maxiter: int = 1000,
    batch_mean_sizes: np.ndarray | None = None,
    design: BaselineDesign | None = None,
) -> LatentFit:
    if (
        states < 2
        or not (
            modulate_baseline
            or (modulate_marks and mark_codes)
        )
    ):
        raise ValueError(
            "Latent states must modulate baseline or observed marks.",
        )

    if len(mark_codes) != len(n_categories):
        raise ValueError("Each mark requires its category count.")

    excitation = excitation or cross_excitation
    timeline = (
        prepare_excitation(
            timestamps, event_dimensions,
            starts, ends, interval_dimensions,
        )
        if excitation
        else None
    )
    evaluate, boundaries, origin, scale = prepare_latent(
        timestamps, event_dimensions,
        starts, ends,
        interval_dimensions, n_dimensions,
        calendar=calendar,
        trend=trend,
        changepoints=changepoints,
        arrival_mask=arrival_mask,
        mark_codes=mark_codes,
        excitation=excitation,
        timeline=timeline,
        design=design,
    )
    arrival_dims = (
        event_dimensions
        if arrival_mask is None
        else event_dimensions[arrival_mask]
    )

    totals = np.bincount(arrival_dims, minlength=n_dimensions)
    exposure = np.bincount(
        interval_dimensions,
        weights=(ends - starts) / np.timedelta64(1, "h"),
        minlength=n_dimensions,
    )

    _, _, cp = parameter_slices(
        calendar, trend,
        0 if changepoints is None else len(changepoints),
    )
    (
        unpack,
        penalty,
        bounds,
        constraints,
        initialize,
        pullback,
    ) = prepare_latent_parameters(
        event_dimensions, totals, exposure, states,
        cp.stop if design is None else design.size,
        modulate_baseline=modulate_baseline,
        modulate_marks=modulate_marks,
        calendar=calendar,
        mark_codes=mark_codes,
        n_categories=n_categories,
        excitation=excitation,
        cross_excitation=cross_excitation,
        regularization=regularization,
        mark_regularization=mark_regularization,
        mark_smoothing=mark_smoothing,
        batch_mean_sizes=batch_mean_sizes,
        design=design,
        return_gradient=True,
    )

    def objective(vector: np.ndarray) -> tuple[float, np.ndarray]:
        if not np.all(np.isfinite(vector)):
            return np.inf, np.zeros_like(vector)

        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                parameters = unpack(vector)
                likelihood, gradients = evaluate(*parameters, gradient=True)
                loss = -likelihood + penalty(vector)
                gradient = pullback(vector, parameters, gradients)

        except (FloatingPointError, np.linalg.LinAlgError):
            return np.inf, np.zeros_like(vector)

        if not np.isfinite(loss) or not np.all(np.isfinite(gradient)):
            return np.inf, np.zeros_like(vector)

        return float(loss), gradient

    results, attempts = [], []

    # Use multiple initial state contrasts, dwell times and decay rates
    # to mitigate sensitivity to local optima.
    for contrast, dwell, decay in (
        (2., 24., 1 / 24),
        (5., 168., 1.),
    ):
        result = minimize(
            objective,
            initialize(contrast, dwell, decay),
            method="SLSQP" if cross_excitation else "L-BFGS-B",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": maxiter},
        )

        attempts.append(result)

        if (
            result.success
            and np.isfinite(result.fun)
            and all(c["fun"](result.x) >= -1e-8 for c in constraints)
        ):
            results.append(result)

    if not results:
        raise ConvergenceError(
            "Latent-state estimation failed to converge.", attempts,
        )

    result = min(results, key=lambda r: r.fun)

    rates, params, q, multipliers, log_marks, alpha, beta = unpack(result.x)

    ll, filtered = evaluate(
        rates, params, q, multipliers,
        log_marks, alpha, beta,
        return_states=True,
    )

    temporal, _ = evaluate(rates, params, q, multipliers, (), alpha, beta)

    # Order states by increasing baseline multiplier for consistent interpretation;
    # ties retain the original state order.
    order = np.argsort(multipliers, kind="stable")
    terminal = None

    if timeline is not None:
        _, _, terminal = excitation_terms(*timeline, alpha, beta)

    return LatentFit(
        rates,
        params,
        q[np.ix_(order, order)],
        multipliers[order],
        tuple(np.exp(m[order]) for m in log_marks),
        alpha,
        beta,
        terminal,
        ll,
        temporal,
        boundaries,
        filtered[:, order],
        origin,
        scale,
        result,
    )
