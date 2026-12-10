from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit


class ArrivalPath(NamedTuple):
    times: np.ndarray
    dimensions: np.ndarray
    sizes: np.ndarray
    states: np.ndarray


@njit(cache=True)
def simulate_arrivals(
    boundaries: np.ndarray,
    baseline: np.ndarray,
    slope: float,
    q: np.ndarray,
    initial: np.ndarray,
    multipliers: np.ndarray,
    alpha: np.ndarray,
    beta: float,
    terminal: np.ndarray,
    support: np.ndarray,
    batch_cdf: np.ndarray,
    start: float,
    rng: np.random.Generator,
    max_arrivals: int,
    batch_kind: int = 0,
    batch_parameter: np.ndarray | None = None,
    interval_slopes: np.ndarray | None = None,
) -> ArrivalPath:
    # Joint thinning of arrivals and CTMC jumps, with a piecewise intensity envelope.
    state = np.searchsorted(initial, rng.random(), side="right")
    excitation = terminal.copy()
    times = []
    dimensions = []
    sizes = []
    states = []
    n_arrivals = 0
    time = boundaries[0]

    for i in range(len(boundaries) - 1):
        left, right = boundaries[i:i + 2]
        rates = baseline[i]
        local_slope = slope if interval_slopes is None else interval_slopes[i]
        total_rate = rates.sum()

        while time < right:
            offset = time - left
            peak = np.exp(
                local_slope * (right - left if local_slope > 0 else offset)
            )
            bound = (
                total_rate * multipliers[state] * peak
                + excitation.sum() - q[state, state]
            )

            if not np.isfinite(bound):
                raise FloatingPointError("Non-finite forecast intensity.")

            if bound <= 0.:
                excitation *= np.exp(-beta * (right - time))
                time = right
                continue

            step = rng.exponential(1 / bound)
            candidate = time + step

            if candidate >= right:
                excitation *= np.exp(-beta * (right - time))
                time = right
                continue

            if candidate <= time:
                raise FloatingPointError("Forecast intensity exceeds time resolution.")

            excitation *= np.exp(-beta * step)
            time = candidate
            draw = rng.random() * bound
            exit_rate = -q[state, state]

            if draw < exit_rate:
                cumulative = 0.

                for k in range(len(q)):
                    if k != state:
                        cumulative += q[state, k]

                        if draw < cumulative:
                            state = k
                            break

                continue

            draw -= exit_rate
            intensity = (
                rates * multipliers[state] * np.exp(local_slope * (time - left))
                + excitation
            )
            cumulative = 0.

            for d in range(len(rates)):
                cumulative += intensity[d]

                if draw < cumulative:
                    if batch_parameter is not None and batch_kind == 1:
                        size = rng.geometric(batch_parameter[d])

                    elif batch_parameter is not None and batch_kind == 2:
                        size = 1 + rng.poisson(batch_parameter[d])

                    else:
                        size = support[np.searchsorted(
                            batch_cdf[d], rng.random(), side="right",
                        )]

                    if alpha.ndim == 1:
                        excitation[d] += alpha[d] * size

                    else:
                        excitation += alpha[:, d] * size

                    n_arrivals += 1

                    if n_arrivals > max_arrivals:
                        raise RuntimeError("Simulation exceeded max_arrivals.")

                    if time >= start:
                        times.append(time)
                        dimensions.append(d)
                        sizes.append(size)
                        states.append(state)

                    break

    return ArrivalPath(
        np.array(times, dtype=np.float64),
        np.array(dimensions, dtype=np.int64),
        np.array(sizes, dtype=np.int64),
        np.array(states, dtype=np.int64),
    )
