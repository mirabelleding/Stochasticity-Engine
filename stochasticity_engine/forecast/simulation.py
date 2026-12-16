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
            # Bound the baseline by its maximum over the remaining interval.
            # Excitation decays between jumps, and the CTMC exit rate is
            # constant until a state transition.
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
                raise FloatingPointError(
                    "Forecast intensity exceeds time resolution.",
                )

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
            trend_multiplier = np.exp(local_slope * (time - left))
            cumulative = 0.

            for d in range(len(rates)):
                cumulative += (
                    rates[d] * multipliers[state] * trend_multiplier
                    + excitation[d]
                )

                if draw < cumulative:
                    if batch_parameter is not None and batch_kind == 1:
                        size = rng.geometric(batch_parameter[d])

                    elif batch_parameter is not None and batch_kind == 2:
                        size = 1 + rng.poisson(batch_parameter[d])

                    else:
                        size = support[np.searchsorted(
                            batch_cdf[d], rng.random(),
                            side="right",
                        )]

                    if alpha.ndim == 1:
                        excitation[d] += alpha[d] * size

                    else:
                        for target in range(len(rates)):
                            excitation[target] += alpha[target, d] * size

                    n_arrivals += 1

                    if n_arrivals > max_arrivals:
                        raise RuntimeError("Simulation exceeded max_arrivals.")

                    # Simulate through the gap to propagate excitation and latent states,
                    # but retain only arrivals within the requested forecast window.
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


@njit(cache=True)
def simulate_paths(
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
    batch_kind: int,
    batch_parameter: np.ndarray | None,
    interval_slopes: np.ndarray | None,
    edges: np.ndarray,
    n_simulations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Retain the sequential RNG stream while removing per-path Python dispatch.
    counts = np.zeros(n_simulations, dtype=np.int64)
    hourly = np.zeros((n_simulations, len(edges) - 1), dtype=np.int64)
    first_arrivals = np.full(n_simulations, np.inf)
    first_states = np.zeros((len(q), baseline.shape[1]))

    for i in range(n_simulations):
        path = simulate_arrivals(
            boundaries,
            baseline,
            slope,
            q,
            initial,
            multipliers,
            alpha,
            beta,
            terminal,
            support,
            batch_cdf,
            start,
            rng,
            max_arrivals,
            batch_kind,
            batch_parameter,
            interval_slopes,
        )
        bin_index = 0

        for j in range(len(path.times)):
            size = path.sizes[j]
            counts[i] += size

            # Arrival times are ordered, so each hourly edge is visited at most once.
            while path.times[j] >= edges[bin_index + 1]:
                bin_index += 1

            hourly[i, bin_index] += size

        if len(path.times):
            first_arrivals[i] = path.times[0]
            first_states[path.states[0], path.dimensions[0]] += 1

    return counts, hourly, first_arrivals, first_states
