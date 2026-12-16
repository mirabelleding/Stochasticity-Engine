from __future__ import annotations

import numpy as np
from numba import njit

from stochasticity_engine.core._types import ExcitationTimeline

BRANCHING_LIMIT = 1 - 1e-6


def prepare_excitation(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
) -> ExcitationTimeline:
    times = np.concatenate((timestamps, starts, ends))
    unit, step = np.datetime_data(times.dtype)
    hours_per_tick = float(np.timedelta64(step, unit) / np.timedelta64(1, "h"))

    # Stable sorting puts arrivals before boundaries at each exact timestamp.
    order = np.argsort(times, kind="stable")
    ticks = times[order].astype(np.int64)
    offsets = np.r_[
        0,
        np.flatnonzero(ticks[1:] != ticks[:-1]) + 1,
        ticks.size,
    ]
    dimensions = np.concatenate((
        event_dimensions,
        interval_dimensions,
        interval_dimensions,
    ))

    return (
        ticks[offsets[:-1]], offsets, order,
        dimensions[order], len(timestamps), hours_per_tick,
    )


@njit(cache=True, inline="always")
def _advance(
    dimension: int,
    tick: int,
    last: np.ndarray,
    state: np.ndarray,
    active: np.ndarray,
    integrated: np.ndarray,
    hours_per_tick: float,
    beta: float,
) -> None:
    if tick == last[dimension]:
        return

    # Unsigned tick difference preserves small gaps and avoids signed overflow.
    duration = (np.uint64(tick) - np.uint64(last[dimension])) * hours_per_tick
    value = state[dimension]

    if value != 0.0:
        x = beta * duration
        decay = np.exp(-x)

        # Avoid a second transcendental evaluation except near cancellation.
        if active[dimension]:
            mass = -np.expm1(-x) if x < .1 else 1 - decay
            integrated[dimension] += value * (mass / beta)

        state[dimension] = value * decay
    last[dimension] = tick


@njit(cache=True)
def excitation_terms(
    ticks: np.ndarray,
    offsets: np.ndarray,
    order: np.ndarray,
    dimensions: np.ndarray,
    n_events: int,
    hours_per_tick: float,
    alpha: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # alpha[d] for self-excitation, alpha[target, source] for cross-excitation.
    n_dimensions = alpha.shape[0]
    n_intervals = (order.size - n_events) // 2

    last = np.full(n_dimensions, ticks[0], dtype=np.int64)
    active = np.zeros(n_dimensions, dtype=np.int64)
    state = np.zeros(n_dimensions)
    integrated = np.zeros(n_dimensions)
    events = np.empty(n_events)

    for group in range(ticks.size):
        tick = ticks[group]
        lo, hi = offsets[group], offsets[group + 1]
        event_end = lo

        while event_end < hi and order[event_end] < n_events:
            event_end += 1

        if alpha.ndim == 2 and event_end > lo:
            for d in range(n_dimensions):
                _advance(
                    d, tick, last,
                    state, active, integrated,
                    hours_per_tick, beta,
                )

        # All simultaneous arrivals see the same pre-jump history H(t-).
        for i in range(lo, event_end):
            d = dimensions[i]

            if alpha.ndim == 1:
                _advance(
                    d, tick, last,
                    state, active, integrated,
                    hours_per_tick, beta,
                )
            events[order[i]] = state[d]

        for i in range(event_end, hi):
            d = dimensions[i]
            _advance(
                d, tick, last,
                state, active, integrated,
                hours_per_tick, beta,
            )
            active[d] += (
                1
                if order[i] < n_events + n_intervals
                else -1
            )

        if alpha.ndim == 1:
            for i in range(lo, event_end):
                d = dimensions[i]
                state[d] += alpha[d]

        elif event_end > lo:
            for d in range(n_dimensions):
                for i in range(lo, event_end):
                    state[d] += alpha[d, dimensions[i]]

    # Retain history at the global observation end, even after exposure ends.
    for d in range(n_dimensions):
        _advance(
            d, ticks[-1], last,
            state, active, integrated,
            hours_per_tick, beta,
        )

    return events, integrated, state


@njit(cache=True, inline="always")
def _retreat(
    dimension: int,
    tick: int,
    last: np.ndarray,
    response: np.ndarray,
    derivative: np.ndarray,
    active: np.ndarray,
    hours_per_tick: float,
    beta: float,
) -> None:
    if tick == last[dimension]:
        return

    duration = (np.uint64(last[dimension]) - np.uint64(tick)) * hours_per_tick
    x = beta * duration
    decay = np.exp(-x)
    q = response[dimension]
    derivative[dimension] = decay * (derivative[dimension] - x * q)
    response[dimension] = decay * q

    if active[dimension]:
        mass = -np.expm1(-x) if x < .1 else 1 - decay
        integral = mass / beta
        response[dimension] += integral
        # d integral / d log(beta); use a series near zero.
        if x < 0.01:
            derivative[dimension] -= duration * x * (
                0.5 - x / 3
                + x*x / 8
                - x**3 / 30
                + x**4 / 144
            )

        else:
            derivative[dimension] += duration * decay - integral
    last[dimension] = tick


@njit(cache=True)
def excitation_gradient(
    ticks: np.ndarray,
    offsets: np.ndarray,
    order: np.ndarray,
    dimensions: np.ndarray,
    n_events: int,
    hours_per_tick: float,
    alpha: np.ndarray,
    beta: float,
    event_weights: np.ndarray,
) -> tuple[np.ndarray, float]:
    # Reverse response: future exposed integral minus weighted future arrivals.
    n_dimensions = alpha.shape[0]
    n_intervals = (order.size - n_events) // 2

    last = np.full(n_dimensions, ticks[-1], dtype=np.int64)
    active = np.zeros(n_dimensions, dtype=np.int64)
    response = np.zeros(n_dimensions)
    derivative = np.zeros(n_dimensions)
    gradient = np.zeros_like(alpha)
    decay_gradient = 0.0

    for group in range(ticks.size - 1, -1, -1):
        tick = ticks[group]
        lo, hi = offsets[group], offsets[group + 1]
        event_end = lo

        while event_end < hi and order[event_end] < n_events:
            event_end += 1

        if alpha.ndim == 2 and event_end > lo:
            for d in range(n_dimensions):
                _retreat(
                    d, tick, last,
                    response, derivative, active,
                    hours_per_tick, beta,
                )

        # Exclude all events at this timestamp from the future response.
        for i in range(lo, event_end):
            source = dimensions[i]

            if alpha.ndim == 1:
                _retreat(
                    source, tick, last,
                    response, derivative, active,
                    hours_per_tick, beta,
                )
                gradient[source] += response[source]
                decay_gradient += alpha[source] * derivative[source]

            else:
                for target in range(n_dimensions):
                    gradient[target, source] += response[target]
                    decay_gradient += alpha[target, source] * derivative[target]

        for i in range(event_end, hi):
            d = dimensions[i]
            _retreat(
                d, tick, last,
                response, derivative, active,
                hours_per_tick, beta,
            )
            active[d] += (
                -1
                if order[i] < n_events + n_intervals
                else 1
            )

        for i in range(lo, event_end):
            response[dimensions[i]] -= event_weights[order[i]]

    return gradient, decay_gradient
