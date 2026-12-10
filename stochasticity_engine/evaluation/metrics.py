from __future__ import annotations

from typing import Annotated, NamedTuple

import numpy as np

from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.inference.process import ProcessFit


class Evaluation(NamedTuple):
    # Metadata specifies objective direction and which fields appear only in training results.
    n_parameters: Annotated[int, "in_sample"]
    n_occurrences: int
    n_arrivals: int
    exposure_hours: float
    temporal_log_likelihood: Annotated[float, "maximize"]
    mark_log_likelihood: Annotated[float, "maximize"]
    batch_log_likelihood: Annotated[float, "maximize"]
    log_likelihood: Annotated[float, "maximize"]
    aic: Annotated[float | None, "minimize", "in_sample"]
    bic: Annotated[float | None, "minimize", "in_sample"]


def parameter_count(
    fitted: ProcessFit,
    *,
    calendar: bool = False,
    modulate_baseline: bool = False,
) -> int:
    temporal = fitted.temporal
    active = int(np.count_nonzero(temporal.rates > 0))
    # Weekday and hour offsets each have one redundant intercept.
    count = active + (
        len(temporal.params) - (2 if calendar else 0)
        if fitted.baseline_design is None
        else fitted.baseline_design.n_parameters
    )
    alpha = getattr(temporal, "alpha", None)

    if alpha is not None:
        count += (active**2 if alpha.ndim == 2 else active) + 1

    if isinstance(temporal, LatentFit):
        states = len(temporal.multipliers)
        count += states * (states - 1)

        if modulate_baseline:
            count += states - 1

    for mark in fitted.marks.values():
        states = (
            mark.probabilities.shape[0]
            if mark.probabilities.ndim == 3
            else 1
        )
        count += active * (len(mark.categories) - 1) * states

    if fitted.batch is not None:
        count += active * (
            len(fitted.batch.sizes) - 1
            if fitted.batch.distribution == "empirical"
            else 1
        )

    return count


def evaluate_fit(
    fitted: ProcessFit,
    exposure_hours: float,
    *,
    calendar: bool = False,
    modulate_baseline: bool = False,
) -> Evaluation:
    count = parameter_count(
        fitted, calendar=calendar, modulate_baseline=modulate_baseline,
    )
    ll = fitted.log_likelihood

    return Evaluation(
        count, fitted.n_occurrences, fitted.n_arrivals, exposure_hours,
        fitted.temporal_log_likelihood, fitted.mark_log_likelihood,
        fitted.batch_log_likelihood, ll,
        2 * count - 2 * ll,
        float(count * np.log(fitted.n_arrivals) - 2 * ll),
    )
