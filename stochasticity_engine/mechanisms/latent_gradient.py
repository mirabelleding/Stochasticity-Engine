from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.linalg import expm
from scipy.special import exprel, hyp1f1

from stochasticity_engine.mechanisms.latent_state import stationary_distribution


class FilterGradient(NamedTuple):
    log_likelihood: float
    generator: np.ndarray
    hazards: np.ndarray
    emissions: np.ndarray
    slope: float


_GAUSS = np.sqrt(3.) / 6
_EARLY = .25 + _GAUSS
_LATE = .25 - _GAUSS


def _steps(
    q: np.ndarray, relative: np.ndarray,
    rows: np.ndarray, offsets: np.ndarray, widths: np.ndarray,
    slope: float, trend: bool,
):
    if trend:
        left = offsets + (.5 - _GAUSS) * widths
        right = offsets + (.5 + _GAUSS) * widths
        a, b = np.exp(slope * left), np.exp(slope * right)
        weights = widths[:, None] * np.stack((
            _EARLY * a + _LATE * b,
            _LATE * a + _EARLY * b,
        ), axis=1)
        derivative = widths[:, None] * np.stack((
            _EARLY * left * a + _LATE * right * b,
            _LATE * left * a + _EARLY * right * b,
        ), axis=1)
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
    transitions = expm(matrices)

    if not np.isfinite(transitions).all():
        raise FloatingPointError("Invalid latent transition matrix.")

    return matrices, transitions, lengths, weights, derivative


def _propagators(
    q: np.ndarray, relative: np.ndarray, durations: np.ndarray,
    slope: float, trend: bool,
):
    # Limit relative killing underflow without subdividing unexposed gaps.
    contrast = np.any(relative, axis=1)
    counts = np.maximum(
        1, np.ceil(durations * (-np.diag(q)).max() * contrast / 20),
    )

    if trend:
        counts = np.maximum(counts, np.ceil(abs(slope) * durations / .25))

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
        whole = coarse[1][:, 0] @ coarse[1][:, 1]
        halves = fine[1][:, 0] @ fine[1][:, 1]
        refined = halves[::2] @ halves[1::2]
        error = np.max(np.abs(whole - refined), axis=(1, 2))
        scale = np.max(np.abs(refined), axis=(1, 2))
        good = error <= 1e-8 * scale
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
        raise FloatingPointError("Latent trend integration did not reach tolerance.")

    rows, offsets, matrices, transitions, lengths, weights, derivative = (
        np.concatenate(parts) for parts in zip(*accepted)
    )
    order = np.lexsort((offsets, rows))
    k = len(q)

    return (
        np.repeat(rows[order], 2),
        matrices[order].reshape(-1, k, k),
        transitions[order].reshape(-1, k, k),
        lengths[order].ravel(),
        weights[order].ravel(), derivative[order].ravel(),
    )


@njit(cache=True)
def _forward_backward(
    transitions: np.ndarray, offsets: np.ndarray,
    weights: np.ndarray, initial: np.ndarray,
):
    n, k = weights.shape
    before = np.empty((len(transitions), k))
    scales = np.empty(len(transitions))
    filtered = np.empty_like(weights)
    emission_scales = np.empty(n)
    p = initial.copy()
    likelihood = 0.

    for i in range(n):
        if i:
            for j in range(offsets[i - 1], offsets[i]):
                before[j] = p
                p = p @ transitions[j]
                scales[j] = p.sum()
                p /= scales[j]
                likelihood += np.log(scales[j])

        p = p * weights[i]
        emission_scales[i] = p.sum()
        p /= emission_scales[i]
        likelihood += np.log(emission_scales[i])
        filtered[i] = p

    adjoint = np.ones(k)
    emissions = np.empty_like(weights)
    matrices = np.empty_like(transitions)

    for i in range(n - 1, -1, -1):
        emissions[i] = filtered[i] * adjoint
        adjoint = adjoint * weights[i] / emission_scales[i]

        if i:
            for j in range(offsets[i] - 1, offsets[i - 1] - 1, -1):
                adjoint /= scales[j]
                matrices[j] = np.outer(before[j], adjoint)
                adjoint = transitions[j] @ adjoint

    return likelihood, emissions, matrices, adjoint


def filter_gradient(
    q: np.ndarray, durations: np.ndarray,
    hazards: np.ndarray, log_emissions: np.ndarray,
    *, slope: float = 0., trend: bool = False,
) -> FilterGradient:
    # Common killing is integrated exactly, not included in the matrix exponentials.
    common = hazards.min(axis=1)
    relative = hazards - common[:, None]
    integral = durations * exprel(slope * durations)
    integral_gradient = (
        durations**2 * hyp1f1(2., 3., slope * durations) / 2
    )
    varying = trend and slope != 0.
    rows, matrices, transitions, lengths, weights, derivative = _propagators(
        q, relative, durations, slope, varying,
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
    zero_slope = trend and not varying
    size = 3 * k if zero_slope else 2 * k
    blocks = np.zeros((len(matrices), size, size))
    blocks[:, :k, :k] = transpose
    blocks[:, k:2*k, k:2*k] = transpose

    if zero_slope:
        # The additional block computes the first time moment of the Frechet derivative.
        blocks[:, 2*k:, 2*k:] = transpose
        blocks[:, :k, k:2*k] = np.eye(k)
        blocks[:, k:2*k, 2*k:] = normalized
        exponentials = expm(blocks)
        gradients = exponentials[:, k:2*k, 2*k:]
        moments = exponentials[:, :k, 2*k:]
        moment_diagonal = np.diagonal(moments, axis1=1, axis2=2)
        moment_diagonal = moment_diagonal * norms[:, None]
        starts = lengths * (
            np.arange(len(rows)) - offsets[rows]
        )
        derivative = lengths * starts
        ds = -np.sum(
            lengths[:, None]**2 * moment_diagonal * relative[rows]
        )

    else:
        blocks[:, :k, k:] = normalized
        gradients = expm(blocks)[:, :k, k:]
        ds = 0.

    gradients = gradients * norms[:, None, None]
    dq = np.einsum("n,nij->ij", lengths, gradients)
    diagonal = np.diagonal(gradients, axis1=1, axis2=2)
    dh = np.zeros_like(hazards)
    np.add.at(dh, rows, -weights[:, None] * diagonal)
    ds -= np.sum(derivative[:, None] * diagonal * relative[rows])
    ds -= common @ integral_gradient
    dh[np.arange(len(hazards)), hazards.argmin(axis=1)] -= (
        dh.sum(axis=1) + integral
    )

    # Differentiate the stationary initial distribution pi Q = 0, pi 1 = 1.
    potential = np.linalg.solve(
        q + initial[None, :], prior - initial @ prior,
    )
    dq -= np.outer(initial, potential)

    return FilterGradient(float(likelihood), dq, dh, posterior, float(ds))
