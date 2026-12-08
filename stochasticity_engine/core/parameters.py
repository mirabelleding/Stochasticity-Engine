from __future__ import annotations

from itertools import accumulate


def parameter_slices(
    calendar: bool,
    trend: bool,
    n_changepoints: int,
) -> tuple[slice, slice, slice]:
    calendar_end = 31 if calendar else 0
    trend_end = calendar_end + int(trend)
    return (
        slice(0, calendar_end),
        slice(calendar_end, trend_end),
        slice(trend_end, trend_end + n_changepoints),
    )


def parameter_blocks(*sizes: int) -> tuple[slice, ...]:
    edges = tuple(accumulate(sizes, initial=0))
    return tuple(slice(a, b) for a, b in zip(edges, edges[1:]))
