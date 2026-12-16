from __future__ import annotations

from itertools import accumulate

import numpy as np
from numba import njit
from scipy.linalg import eig, expm
from scipy.optimize import approx_fprime
from scipy.special import exprel


@njit(cache=True, inline="always")
def _log_exprel(x: float) -> float:
    # Evaluate log((exp(x) - 1) / x) without overflow for large positive x
    # or cancellation near zero.
    a = abs(x)

    if a == 0.:
        return 0.

    return max(x, 0.) + np.log(-np.expm1(-a) / a)


@njit(cache=True, inline="always")
def _mean_fraction(x: float) -> float:
    a = abs(x)

    if a < .01:
        return .5 + x / 12 - x**3 / 720 + x**5 / 30240

    lower = 1 / a - np.exp(-a) / (-np.expm1(-a))

    return 1 - lower if x > 0. else lower


@njit(cache=True, inline="always")
def _row_dot(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    row: int,
    params: np.ndarray,
) -> float:
    total = 0.

    for j in range(indptr[row], indptr[row + 1]):
        total += data[j] * params[indices[j]]

    return total


@njit(cache=True)
def integrate_design(
    params: np.ndarray,
    hours: np.ndarray,
    log_hours: np.ndarray,
    dimensions: np.ndarray,
    totals: np.ndarray,
    log_rates: np.ndarray | None,
    value_data: np.ndarray,
    value_indices: np.ndarray,
    value_indptr: np.ndarray,
    slope_data: np.ndarray,
    slope_indices: np.ndarray,
    slope_indptr: np.ndarray,
    gradient: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Fused sparse integration and pullback; normalize within each dimension.
    n = len(hours)
    peak = np.full(len(totals), -np.inf)
    weights = np.empty(n)
    change = np.empty(n)

    for i in range(n):
        value = _row_dot(value_data, value_indices, value_indptr, i, params)
        slope = _row_dot(slope_data, slope_indices, slope_indptr, i, params)
        change[i] = slope * hours[i]

        # Exact integral of exp(value + slope*t) over a segment:
        # exp(value) * hours * exprel(slope * hours).
        weight = log_hours[i] + value + _log_exprel(change[i])
        weights[i] = weight
        d = dimensions[i]
        peak[d] = max(peak[d], weight)

    # Dimension-wise log-sum-exp avoids overflow in the sum of segment weights.
    sums = np.zeros(len(totals))

    for i in range(n):
        d = dimensions[i]
        weights[i] = np.exp(weights[i] - peak[d])
        sums[d] += weights[i]

    log_totals = peak + np.log(sums)
    counts = (
        totals.astype(np.float64)
        if log_rates is None
        else np.exp(log_rates + log_totals)
    )

    if not gradient:
        return log_totals, np.empty(0), counts

    gradient = np.zeros(len(params))

    for i in range(n):
        d = dimensions[i]
        expected = weights[i] * counts[d] / sums[d]
        moment = expected * hours[i] * _mean_fraction(change[i])

        for j in range(value_indptr[i], value_indptr[i + 1]):
            gradient[value_indices[j]] += value_data[j] * expected

        for j in range(slope_indptr[i], slope_indptr[i + 1]):
            gradient[slope_indices[j]] += slope_data[j] * moment

    return log_totals, gradient, counts


@njit(cache=True)
def exposure_rates(
    rates: np.ndarray,
    offsets: np.ndarray,
    dimensions: np.ndarray,
    updates: np.ndarray,
) -> np.ndarray:
    # Sum active rates afresh; incremental subtraction can lose small rates.
    active = np.zeros(len(rates), dtype=np.int64)
    totals = np.empty(len(offsets) - 2)

    for i in range(len(totals)):
        for j in range(offsets[i], offsets[i + 1]):
            active[dimensions[j]] += updates[j]

        total = 0.

        for j in range(len(rates)):
            total += rates[j] * active[j]

        totals[i] = total

    return totals


@njit(cache=True)
def _expm2(matrix: np.ndarray, out: np.ndarray) -> None:
    # Compute real eigenvalues and nonnegative diagonal spectral weights
    # of 2x2 Metzler matrices using a numerically stable formulation.
    a, b = matrix[0, 0], matrix[0, 1]
    c, d = matrix[1, 0], matrix[1, 1]

    delta = a - d
    gap = np.hypot(delta, 2 * np.sqrt(b * c))
    shift = 2 * b * c / (gap + abs(delta)) if gap else 0.
    upper = np.exp(max(a, d) + shift)
    lower = np.exp(min(a, d) - shift)
    fraction = -np.expm1(-gap) / gap if gap else 1.
    weight = shift / gap if gap else 0.

    if delta >= 0.:
        out[0, 0] = (1 - weight) * upper + weight * lower
        out[1, 1] = weight * upper + (1 - weight) * lower

    else:
        out[0, 0] = weight * upper + (1 - weight) * lower
        out[1, 1] = (1 - weight) * upper + weight * lower

    out[0, 1] = upper * fraction * b
    out[1, 0] = upper * fraction * c


@njit(cache=True)
def _multiply(left: np.ndarray, right: np.ndarray, out: np.ndarray) -> None:
    n = len(left)

    for i in range(n):
        for j in range(n):
            value = 0.

            for k in range(n):
                value += left[i, k] * right[k, j]

            out[i, j] = value


@njit(cache=True)
def _taylor_expm(
    matrix: np.ndarray,
    out: np.ndarray,
    shift: float,
    scale: float,
    squares: int,
) -> None:
    # Shift to a nonnegative matrix, scale to infinity norm <= 1, then square.
    n = len(matrix)
    scaled = matrix / scale
    shifted = shift / scale

    for i in range(n):
        scaled[i, i] += shifted

    term = np.eye(n)
    out[:, :] = term
    work = np.empty_like(matrix)

    for order in range(1, 19):
        _multiply(term, scaled, work)
        term, work = work, term
        term /= order
        out += term

    out *= np.exp(-shifted)

    for _ in range(squares):
        _multiply(out, out, work)
        out[:, :] = work


@njit(cache=True)
def _batch_expm(matrices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    output = np.empty_like(matrices)
    fallback = np.zeros(len(matrices), dtype=np.bool_)
    n = matrices.shape[1]

    for index in range(len(matrices)):
        matrix = matrices[index]
        shift = 0.
        valid = True

        # Restrict the specialized exponential kernel to bounded, finite
        # Metzler matrices; delegate other cases to SciPy.
        for i in range(n):
            shift = max(shift, -matrix[i, i])

            for j in range(n):
                value = matrix[i, j]

                if (
                    not np.isfinite(value)
                    or abs(value) > 128.
                    or (i != j and value < 0.)
                ):
                    valid = False

        if not valid:
            fallback[index] = True
            continue

        if n == 2:
            _expm2(matrix, output[index])

        else:
            norm = 0.

            for i in range(n):
                total = shift

                for j in range(n):
                    total += matrix[i, j]

                norm = max(norm, total)

            if norm > 128.:
                fallback[index] = True
                continue

            scale = 1.
            squares = 0

            while norm > scale:
                scale *= 2
                squares += 1

            _taylor_expm(matrix, output[index], shift, scale, squares)

    return output, fallback


def small_expm(matrices: np.ndarray) -> np.ndarray:
    """Batched exponentials of small Metzler matrices, with a SciPy fallback."""
    n = matrices.shape[-1]

    if n not in (2, 3, 4, 6, 9) or matrices.dtype != np.float64:
        return expm(matrices)

    flat = np.ascontiguousarray(matrices.reshape(-1, n, n))
    output, fallback = _batch_expm(flat)

    if np.any(fallback):
        output[fallback] = expm(flat[fallback])

    return output.reshape(matrices.shape)


def log_exprel(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.) + np.log(exprel(-np.abs(x)))


def mean_fraction(x: np.ndarray) -> np.ndarray:
    # d log(exprel(x)) / dx; series avoids cancellation near zero.
    x = np.asarray(x, dtype=float)
    a = np.abs(x)

    small = a < 0.01
    result = np.empty_like(x)
    z = x[small]
    result[small] = (
        0.5 + z / 12
        - z**3 / 720
        + z**5 / 30240
    )
    z = a[~small]
    lower = 1 / z - np.exp(-z) / (-np.expm1(-z))
    result[~small] = np.where(x[~small] > 0, 1 - lower, lower)

    return result


def parameter_blocks(*sizes: int) -> tuple[slice, ...]:
    edges = tuple(accumulate(sizes, initial=0))

    return tuple(slice(a, b) for a, b in zip(edges, edges[1:]))


def spectral_radius(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def spectral_radius_gradient(matrix: np.ndarray) -> np.ndarray:
    values, left, right = eig(matrix, left=True, right=True)
    index = values.real.argmax()
    u, v = left[:, index].real, right[:, index].real
    overlap = u @ v

    # For a simple Perron root, d rho / d B_ij = u_i*v_j / (u^T*v).
    if (
        np.count_nonzero(np.isclose(values, values[index])) == 1
        and abs(overlap) > 1e-10
    ):
        return np.outer(u, v) / overlap

    # Fall back to finite differences for repeated or ill-conditioned Perron roots.
    return approx_fprime(
        matrix.ravel(),
        lambda p: spectral_radius(p.reshape(matrix.shape)),
    ).reshape(matrix.shape)
