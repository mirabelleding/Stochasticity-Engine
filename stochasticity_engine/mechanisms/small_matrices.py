from __future__ import annotations

import numpy as np
from numba import njit
from scipy.linalg import expm


@njit(cache=True)
def _expm2(matrix: np.ndarray, out: np.ndarray) -> None:
    # Stable real eigenvalues and nonnegative spectral weights for Metzler matrices.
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
