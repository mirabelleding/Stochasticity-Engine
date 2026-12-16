from __future__ import annotations

from typing import NamedTuple, TypeAlias

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import exprel, hyp1f1, logsumexp

from stochasticity_engine.mechanisms.computation import small_expm

StepMatrices: TypeAlias = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]
Propagators: TypeAlias = tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]


def generator(transition_rates: np.ndarray) -> np.ndarray:
    # Q_ij >= 0 for i != j; rows sum to zero.
    return (
        transition_rates
        - np.diag(transition_rates.sum(axis=1))
    )


def stationary_distribution(q: np.ndarray) -> np.ndarray:
    # Solve pi Q = 0 with the normalization constraint sum(pi) = 1.
    # Replace one redundant balance equation with that constraint.
    equations = q.T.copy()
    equations[-1] = 1.
    rhs = np.zeros(len(q))
    rhs[-1] = 1.

    return np.linalg.solve(equations, rhs)


def _constant_step(
    probabilities: np.ndarray,
    q: np.ndarray,
    hazard: np.ndarray,
    duration: float,
) -> tuple[np.ndarray, float]:
    killed = q - np.diag(hazard)
    # Remove common exponential decay before exponentiating long intervals.
    shift = -float(hazard.min())

    if duration * np.ptp(hazard) > 500:
        shift = float(np.linalg.eigvals(killed).real.max())

    mass = (
        probabilities
        @ expm(
            (killed - shift * np.eye(len(q)))
            * duration
        )
    )
    mass = np.maximum(mass, 0.)
    total = mass.sum()

    if not np.isfinite(total):
        raise FloatingPointError("Non-finite latent-state mass.")

    if total == 0.:
        # Subdivide if survival mass underflows; reducible generators may have
        # inaccessible, slowly decaying states.
        p, left = _constant_step(probabilities, q, hazard, duration / 2)
        p, right = _constant_step(p, q, hazard, duration / 2)

        return p, left + right

    return mass / total, float(np.log(total) + shift * duration)


def _trend_step(
    probabilities: np.ndarray,
    q: np.ndarray,
    hazard: np.ndarray,
    duration: float,
    slope: float,
) -> tuple[np.ndarray, float]:
    # A common hazard affects survival but not the normalized state.
    common = hazard.min()
    relative = hazard - common

    # Normalized forward equation: p' = pQ - p*h + p*E[h].
    # The log-survival derivative is -E[h].
    def derivative(t: float, y: np.ndarray) -> np.ndarray:
        # Keep the ODE on the probability simplex despite numerical drift.
        p = y[:-1] / y[:-1].sum()
        h = relative * np.exp(slope * t)
        mean = p @ h

        return np.r_[p @ q + p * (mean - h), -mean]

    result = solve_ivp(
        derivative,
        (0., duration),
        np.r_[probabilities, 0.],
        method="LSODA",
        rtol=1e-10,
        atol=1e-12,
        t_eval=[duration],
    )

    if not result.success:
        raise FloatingPointError(result.message)

    p = np.maximum(result.y[:-1, -1], 0.)
    total = p.sum()
    log_survival = (
        result.y[-1, -1]
        - common * duration * exprel(slope * duration)
    )

    if (
        not np.isfinite(total)
        or total <= 0.
        or not np.isfinite(log_survival)
    ):
        raise FloatingPointError("Invalid latent-state ODE solution.")

    return p / total, float(log_survival)


def filter_states(
    q: np.ndarray,
    initial: np.ndarray,
    durations: np.ndarray,
    hazards: np.ndarray,
    log_emissions: np.ndarray,
    *,
    slope: float | np.ndarray = 0.,
    return_states: bool = False,
) -> tuple[float, np.ndarray]:
    # Row-vector filtering; emission rows correspond to boundary timestamps.
    if not np.all(np.isfinite(initial)):
        raise FloatingPointError(
            "Non-finite initial latent-state probabilities.",
        )

    slopes = np.broadcast_to(np.asarray(slope, dtype=float), durations.shape)
    p = initial
    likelihood = 0.
    states = np.empty_like(log_emissions) if return_states else None

    for i, emission in enumerate(log_emissions):
        if i:
            hazard = hazards[i - 1]
            duration = durations[i - 1]
            local_slope = slopes[i - 1]

            if np.all(hazard == hazard[0]):
                # A common hazard changes survival but gives no state information.
                p = p @ expm(q * duration)
                p /= p.sum()
                increment = (
                    -hazard[0] * duration * exprel(local_slope * duration)
                    if hazard[0]
                    else 0.
                )

            elif local_slope:
                p, increment = _trend_step(p, q, hazard, duration, local_slope)

            else:
                p, increment = _constant_step(p, q, hazard, duration)

            if (
                not np.all(np.isfinite(p))
                or not np.isfinite(increment)
            ):
                raise FloatingPointError("Non-finite latent-state propagation.")

            likelihood += increment

        if np.any(emission):
            # Apply the emission update in log space to avoid underflow;
            # its normalizing constant contributes to the log-likelihood.
            with np.errstate(divide="ignore"):
                weights = np.log(p) + emission
            normalizer = logsumexp(weights)

            if not np.isfinite(normalizer):
                return (
                    -np.inf,
                    np.full_like(
                        states
                        if return_states
                        else p,
                        np.nan
                    )
                )

            p = np.exp(weights - normalizer)
            likelihood += normalizer

        if return_states:
            states[i] = p

    return float(likelihood), states if return_states else p


class FilterGradient(NamedTuple):
    log_likelihood: float
    generator: np.ndarray
    hazards: np.ndarray
    emissions: np.ndarray
    slope: float | np.ndarray


_GAUSS = np.sqrt(3.) / 6
_EARLY = .25 + _GAUSS
_LATE = .25 - _GAUSS


def _steps(
    q: np.ndarray,
    relative: np.ndarray,
    rows: np.ndarray,
    offsets: np.ndarray,
    widths: np.ndarray,
    slope: np.ndarray,
    trend: bool,
) -> StepMatrices:
    if trend:
        left = offsets + (.5 - _GAUSS) * widths
        right = offsets + (.5 + _GAUSS) * widths
        a, b = np.exp(slope[rows] * left), np.exp(slope[rows] * right)
        weights = widths[:, None] * np.stack((
            _EARLY * a + _LATE * b,
            _LATE * a + _EARLY * b,
        ),
        axis=1)
        derivative = widths[:, None] * np.stack((
            _EARLY * left * a + _LATE * right * b,
            _LATE * left * a + _EARLY * right * b,
        ),
        axis=1)
        lengths = np.broadcast_to(widths[:, None] / 2, weights.shape)

    else:
        weights = widths[:, None]
        derivative = np.zeros_like(weights)
        lengths = weights

    matrices = lengths[..., None, None] * q
    diagonal = np.arange(len(q))
    matrices[..., diagonal, diagonal] -= (
        weights[..., None] * relative[rows, None, :]
    )

    if trend or len(q) == 2:
        transitions = small_expm(matrices)

    else:
        # Identical constant-hazard steps have identical transition matrices.
        k = len(q)
        unique, inverse = np.unique(
            matrices[:, 0].reshape(-1, k*k),
            axis=0,
            return_inverse=True,
        )
        transitions = small_expm(unique.reshape(-1, k, k))[inverse, None]

    if not np.isfinite(transitions).all():
        raise FloatingPointError("Invalid latent transition matrix.")

    return matrices, transitions, lengths, weights, derivative


@njit(cache=True)
def _step_agreement(coarse: np.ndarray, fine: np.ndarray) -> np.ndarray:
    # Compare the coarse two-step product with the four refined steps.
    n, _, k, _ = coarse.shape
    good = np.empty(n, dtype=np.bool_)
    left = np.empty((k, k))
    right = np.empty((k, k))

    for i in range(n):
        for row in range(k):
            for column in range(k):
                a = b = 0.

                for j in range(k):
                    a += fine[2*i, 0, row, j] * fine[2*i, 1, j, column]
                    b += fine[2*i + 1, 0, row, j] * fine[2*i + 1, 1, j, column]

                left[row, column] = a
                right[row, column] = b

        error = scale = 0.
        finite = True

        for row in range(k):
            for column in range(k):
                a = b = 0.

                for j in range(k):
                    a += coarse[i, 0, row, j] * coarse[i, 1, j, column]
                    b += left[row, j] * right[j, column]

                finite = finite and np.isfinite(a) and np.isfinite(b)
                error = max(error, abs(a - b))
                scale = max(scale, abs(b))

        good[i] = finite and error <= 1e-8 * scale

    return good


def _propagators(
    q: np.ndarray,
    relative: np.ndarray,
    durations: np.ndarray,
    slope: np.ndarray,
    trend: bool,
) -> Propagators:
    # Limit relative killing underflow without subdividing unexposed gaps.
    contrast = np.any(relative, axis=1)
    counts = np.maximum(
        1, np.ceil(durations * (-np.diag(q)).max() * contrast / 20),
    )

    if trend:
        counts = np.maximum(counts, np.ceil(np.abs(slope) * durations / .25))

    counts = counts.astype(np.int64)
    rows = np.repeat(np.arange(len(durations)), counts)
    widths = durations[rows] / counts[rows]
    offsets = widths * (
        np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)
    )

    if not trend:
        matrices, transitions, lengths, weights, derivative = _steps(
            q, relative, rows, offsets, widths, slope, False,
        )

        return (
            rows, matrices[:, 0], transitions[:, 0],
            lengths.ravel(), weights.ravel(), derivative.ravel(),
        )

    accepted = []
    accepted_count = 0
    budget = max(16384, 64 * len(rows))
    constant = slope[rows] == 0.

    if np.any(constant):
        matrices, transitions, lengths, weights, derivative = _steps(
            q,
            relative,
            rows[constant],
            offsets[constant],
            widths[constant],
            slope,
            False,
        )
        constant_steps = (
            rows[constant], matrices[:, 0], transitions[:, 0],
            lengths.ravel(), weights.ravel(), derivative.ravel(),
        )
        rows, offsets, widths = (
            array[~constant] for array in (rows, offsets, widths)
        )

        if not len(rows):
            return constant_steps

    # Fourth-order commutator-free exponential integration, checked by step doubling.
    for _ in range(13):
        coarse = _steps(q, relative, rows, offsets, widths, slope, True)
        fine_rows = np.repeat(rows, 2)
        half = np.repeat(widths / 2, 2)
        fine_offsets = (
            np.repeat(offsets, 2)
            + np.tile([0., 1.], len(rows)) * half
        )

        if accepted_count + len(fine_rows) > budget:
            raise FloatingPointError("Latent trend refinement budget exceeded.")

        fine = _steps(q, relative, fine_rows, fine_offsets, half, slope, True)
        good = _step_agreement(coarse[1], fine[1])
        keep = np.repeat(good, 2)

        if np.any(good):
            accepted.append((
                fine_rows[keep], fine_offsets[keep],
                *(a[keep] for a in fine),
            ))
            accepted_count += np.count_nonzero(keep)

        if np.all(good):
            break

        rows = fine_rows[~keep]
        offsets = fine_offsets[~keep]
        widths = half[~keep]

    else:
        raise FloatingPointError(
            "Latent trend integration did not reach tolerance.",
        )

    rows, offsets, matrices, transitions, lengths, weights, derivative = (
        np.concatenate(parts) for parts in zip(*accepted)
    )
    order = np.lexsort((offsets, rows))
    k = len(q)

    varying_steps = (
        np.repeat(rows[order], 2),
        matrices[order].reshape(-1, k, k),
        transitions[order].reshape(-1, k, k),
        lengths[order].ravel(),
        weights[order].ravel(),
        derivative[order].ravel(),
    )

    if not np.any(constant):
        return varying_steps

    combined = tuple(
        np.concatenate((a, b))
        for a, b in zip(constant_steps, varying_steps)
    )
    order = np.argsort(combined[0], kind="stable")

    return tuple(array[order] for array in combined)


@njit(cache=True)
def _forward_backward(
    transitions: np.ndarray,
    offsets: np.ndarray,
    weights: np.ndarray,
    initial: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    n, k = weights.shape

    before = np.empty((len(transitions), k))
    scales = np.empty(len(transitions))
    filtered = np.empty_like(weights)
    emission_scales = np.empty(n)
    p = initial.copy()
    work = np.empty(k)
    likelihood = 0.

    for i in range(n):
        if i:
            for j in range(offsets[i - 1], offsets[i]):
                before[j] = p
                total = 0.

                for column in range(k):
                    value = 0.

                    for row in range(k):
                        value += p[row] * transitions[j, row, column]

                    work[column] = value
                    total += value

                scales[j] = total
                p[:] = work / total
                likelihood += np.log(total)

        p *= weights[i]
        emission_scales[i] = p.sum()
        p /= emission_scales[i]
        likelihood += np.log(emission_scales[i])
        filtered[i] = p

    adjoint = np.ones(k)
    emissions = np.empty_like(weights)
    matrices = np.empty_like(transitions)

    for i in range(n - 1, -1, -1):
        emissions[i] = filtered[i] * adjoint
        adjoint *= weights[i] / emission_scales[i]

        if i:
            for j in range(offsets[i] - 1, offsets[i - 1] - 1, -1):
                adjoint /= scales[j]

                for row in range(k):
                    value = 0.

                    for column in range(k):
                        matrices[j, row, column] = before[j, row] * adjoint[column]
                        value += transitions[j, row, column] * adjoint[column]

                    work[row] = value

                adjoint[:] = work

    return likelihood, emissions, matrices, adjoint


def filter_gradient(
    q: np.ndarray,
    durations: np.ndarray,
    hazards: np.ndarray,
    log_emissions: np.ndarray,
    *,
    slope: float | np.ndarray = 0.,
    trend: bool = False,
) -> FilterGradient:
    # Common killing is integrated exactly, not included in the matrix exponentials.
    common = hazards.min(axis=1)
    relative = hazards - common[:, None]
    scalar = np.ndim(slope) == 0
    slopes = np.broadcast_to(np.asarray(slope, dtype=float), durations.shape)

    integral = durations * exprel(slopes * durations)
    integral_gradient = (
        durations**2 * hyp1f1(2., 3., slopes * durations) / 2
    )

    varying = trend and np.any(slopes != 0.)
    rows, matrices, transitions, lengths, weights, derivative = _propagators(
        q, relative, durations, slopes, varying,
    )

    offsets = np.searchsorted(rows, np.arange(len(durations) + 1))
    peaks = log_emissions.max(axis=1)
    emissions = np.exp(log_emissions - peaks[:, None])
    initial = stationary_distribution(q)

    likelihood, posterior, adjoints, prior = _forward_backward(
        np.ascontiguousarray(transitions), offsets, emissions, initial,
    )
    likelihood += peaks.sum() - common @ integral

    if not np.isfinite(likelihood):
        raise FloatingPointError("Invalid latent likelihood.")

    # L_exp(A.T, W) is the adjoint of the matrix exponential at A.
    k = len(q)
    norms = np.maximum(1., np.abs(adjoints).max(axis=(1, 2)))
    normalized = adjoints / norms[:, None, None]
    transpose = matrices.transpose(0, 2, 1)

    # Common hazards need no relative-killing slope moment.
    zero = (slopes[rows] == 0.) & trend & np.any(relative[rows], axis=1)
    ordinary = ~zero
    gradients = np.empty_like(matrices)
    ds = np.zeros_like(durations)

    if np.any(ordinary):
        blocks = np.zeros((np.count_nonzero(ordinary), 2*k, 2*k))
        blocks[:, :k, :k] = transpose[ordinary]
        blocks[:, k:, k:] = transpose[ordinary]
        blocks[:, :k, k:] = normalized[ordinary]
        gradients[ordinary] = small_expm(blocks)[:, :k, k:]

    if np.any(zero):
        # Exact local first time moment for constant hazards, including mixed slopes.
        blocks = np.zeros((np.count_nonzero(zero), 3*k, 3*k))
        blocks[:, :k, :k] = transpose[zero]
        blocks[:, k:2*k, k:2*k] = transpose[zero]
        blocks[:, 2*k:, 2*k:] = transpose[zero]
        blocks[:, :k, k:2*k] = np.eye(k)
        blocks[:, k:2*k, 2*k:] = normalized[zero]
        exponentials = small_expm(blocks)
        gradients[zero] = exponentials[:, k:2*k, 2*k:]
        moment_diagonal = np.diagonal(
            exponentials[:, :k, 2*k:],
            axis1=1,
            axis2=2,
        )
        moment_diagonal = moment_diagonal * norms[zero, None]
        starts = lengths[zero] * (np.flatnonzero(zero) - offsets[rows[zero]])
        derivative[zero] = lengths[zero] * starts

        np.add.at(
            ds,
            rows[zero],
            -np.sum(
                lengths[zero, None]**2 * moment_diagonal * relative[rows[zero]],
                axis=1,
            ),
        )

    gradients = gradients * norms[:, None, None]
    dq = np.einsum("n,nij->ij", lengths, gradients)
    diagonal = np.diagonal(gradients, axis1=1, axis2=2)
    dh = np.zeros_like(hazards)

    np.add.at(dh, rows, -weights[:, None] * diagonal)
    np.add.at(
        ds,
        rows,
        -np.sum(derivative[:, None] * diagonal * relative[rows], axis=1),
    )

    ds -= common * integral_gradient
    dh[np.arange(len(hazards)), hazards.argmin(axis=1)] -= (
        dh.sum(axis=1) + integral
    )

    # Differentiate the stationary initial distribution pi Q = 0, pi 1 = 1.
    potential = np.linalg.solve(
        q + initial[None, :], prior - initial @ prior,
    )
    dq -= np.outer(initial, potential)

    return FilterGradient(
        float(likelihood),
        dq,
        dh,
        posterior,
        float(ds.sum()) if scalar else ds,
    )
