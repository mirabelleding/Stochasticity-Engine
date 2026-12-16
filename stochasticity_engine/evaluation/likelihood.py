from __future__ import annotations

from typing import NamedTuple

import numpy as np

from stochasticity_engine.core.outputs import Evaluation
from stochasticity_engine.evaluation.metrics import parameter_count
from stochasticity_engine.inference.fit import ProcessFit
from stochasticity_engine.inference.latent import LatentFit, prepare_latent
from stochasticity_engine.mechanisms.baseline import (
    parameter_slices,
    prepare_baseline_integral,
)
from stochasticity_engine.mechanisms.batch import prepare_batches
from stochasticity_engine.mechanisms.changepoints import changepoint_index
from stochasticity_engine.mechanisms.excitation import (
    excitation_terms,
    prepare_excitation,
)
from stochasticity_engine.mechanisms.periodicity import weekly_hour_index
from stochasticity_engine.mechanisms.trend import elapsed_hours


class History(NamedTuple):
    timestamps: np.ndarray
    event_dimensions: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    interval_dimensions: np.ndarray
    marks: dict[str, np.ndarray]


def _combine(training: History, out_of_sample: History) -> History:
    return History(
        *(
            np.concatenate((a, b))
            for a, b in zip(training[:5], out_of_sample[:5])
        ),
        {
            name: np.concatenate(
                (codes, out_of_sample.marks[name])
            )
            for name, codes in training.marks.items()
        },
    )


def _log_probabilities(probabilities: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(probabilities)


def _categorical_ll(
    probabilities: np.ndarray,
    dimensions: np.ndarray,
    codes: np.ndarray,
) -> float:
    if np.any(codes < 0):
        return -np.inf

    return float(
        _log_probabilities(probabilities[dimensions, codes])
        .sum()
    )


def _batch_ll(fitted: ProcessFit, out_of_sample: History) -> tuple[int, float]:
    if fitted.batch is None or not len(out_of_sample.timestamps):
        return len(out_of_sample.timestamps), 0.

    mask, sizes = prepare_batches(
        out_of_sample.timestamps,
        out_of_sample.event_dimensions,
    )
    ll = fitted.batch.log_probabilities(
        sizes,
        out_of_sample.event_dimensions[mask],
    )

    return len(sizes), float(ll.sum())


def _log_rates(
    fitted: ProcessFit,
    history: History,
    *,
    calendar: bool,
    trend: bool,
    changepoints: np.ndarray | None,
) -> np.ndarray:
    temporal = fitted.temporal
    params = temporal.params

    if fitted.baseline_design is not None:
        values, _ = fitted.baseline_design.matrices(history.timestamps)

        return (
            _log_probabilities(
                temporal.rates[history.event_dimensions]
            )
            + values @ params
        )

    cal, tr, cp = parameter_slices(
        calendar, trend,
        0 if changepoints is None else len(changepoints),
    )
    log_rates = _log_probabilities(temporal.rates[history.event_dimensions])

    if calendar:
        weekdays, hours = np.divmod(weekly_hour_index(history.timestamps), 24)
        log_rates += params[cal][weekdays] + params[cal][7 + hours]

    if trend:
        log_rates += (
            params[tr][0]
            * elapsed_hours(history.timestamps, temporal.origin)
            / temporal.trend_scale_hours
        )

    if cp.start != cp.stop:
        regimes = changepoint_index(history.timestamps, changepoints)
        log_rates += np.r_[0., params[cp]][regimes]

    return log_rates


def _rescale_params(
    fitted: ProcessFit,
    scale: float,
    *,
    calendar: bool,
    trend: bool,
) -> np.ndarray:
    params = fitted.temporal.params

    if not trend or fitted.baseline_design is not None:
        return params

    # Replaying a longer history must not change the fitted hourly slope.
    params = params.copy()
    index = 31 if calendar else 0
    params[index] *= scale / fitted.temporal.trend_scale_hours

    return params


def _replay(
    fitted: ProcessFit,
    history: History,
    *,
    calendar: bool,
    trend: bool,
    changepoints: np.ndarray | None,
    mark_prefix: int | None = None,
) -> float:
    temporal = fitted.temporal
    n_dimensions = len(fitted.dimensions)
    arrival_mask = (
        prepare_batches(
            history.timestamps,
            history.event_dimensions
        )[0]
        if fitted.batch is not None
        else slice(None)
    )
    options = {
        "calendar": calendar,
        "trend": trend,
        "changepoints": changepoints,
    }

    if fitted.baseline_design is not None:
        options["design"] = fitted.baseline_design

    exposure = history.starts, history.ends, history.interval_dimensions
    alpha = getattr(temporal, "alpha", None)
    modulated = {
        name: mark for name, mark in fitted.marks.items()
        if mark.probabilities.ndim == 3
    }

    if isinstance(temporal, LatentFit):
        codes, logs = [], []

        for name, mark in modulated.items():
            values = history.marks[name]
            probabilities = _log_probabilities(mark.probabilities)

            if mark_prefix is not None:
                # A neutral emission marginalizes over unobserved future marks.
                values = values.copy()
                values[mark_prefix:] = probabilities.shape[-1]
                probabilities = np.concatenate(
                    (
                        probabilities,
                        np.zeros((*probabilities.shape[:-1], 1)),
                    ),
                    axis=-1,
                )

            if np.any(values < 0):
                return -np.inf

            codes.append(values)
            logs.append(probabilities)

        evaluate, _, _, scale = prepare_latent(
            history.timestamps, history.event_dimensions,
            *exposure, n_dimensions,
            arrival_mask=(
                None
                if isinstance(arrival_mask, slice)
                else arrival_mask
            ),
            mark_codes=tuple(codes),
            excitation=alpha is not None,
            **options,
        )
        params = _rescale_params(
            fitted, scale,
            calendar=calendar,
            trend=trend,
        )
        ll, _ = evaluate(
            temporal.rates, params,
            temporal.generator, temporal.multipliers,
            tuple(logs), alpha, temporal.beta,
        )

        return ll

    integrate, _, scale = prepare_baseline_integral(
        *exposure, np.zeros(n_dimensions),
        **options,
    )
    params = _rescale_params(
        fitted, scale,
        calendar=calendar,
        trend=trend,
    )
    _, _, integral = integrate(
        params, _log_probabilities(temporal.rates),
        gradient=False,
    )
    log_rates = _log_rates(
        fitted,
        history,
        calendar=calendar,
        trend=trend,
        changepoints=changepoints,
    )

    if alpha is not None:
        timeline = prepare_excitation(
            history.timestamps,
            history.event_dimensions,
            *exposure,
        )
        events, excitation, _ = excitation_terms(
            *timeline,
            alpha,
            temporal.beta,
        )
        log_rates = np.logaddexp(log_rates, _log_probabilities(events))
        integral = integral + excitation

    ll = float(log_rates[arrival_mask].sum() - integral.sum())

    return ll


def evaluate_history(
    fitted: ProcessFit,
    training: History,
    out_of_sample: History,
    *,
    calendar: bool = False,
    trend: bool = False,
    changepoints: np.ndarray | None = None,
    modulate_baseline: bool = False,
    reuse_training: bool = False,
) -> Evaluation:
    if (
        not len(out_of_sample.starts)
        or np.any(out_of_sample.starts < fitted.observation_end)
    ):
        raise ValueError(
            "Out-of-sample exposure must start at or after observation_end."
        )

    if np.any(out_of_sample.timestamps < fitted.observation_end):
        raise ValueError(
            "Out-of-sample occurrences must be at or after observation_end."
        )

    options = {
        "calendar": calendar,
        "trend": trend,
        "changepoints": changepoints,
    }

    # The conditional log-likelihood is the difference of fixed-parameter
    # prefix log-likelihoods.
    history = _combine(training, out_of_sample)
    modulated = any(
        m.probabilities.ndim == 3
        for m in fitted.marks.values()
    )

    if reuse_training:
        # Only the model that owns the original training history may opt in.
        old_joint = (
            fitted.temporal.log_likelihood
            if modulated
            else fitted.temporal_log_likelihood
        )

    else:
        old_joint = _replay(fitted, training, **options)

    temporal_joint = _replay(
        fitted, history,
        mark_prefix=len(training.timestamps) if modulated else None,
        **options,
    )
    temporal_ll = temporal_joint - old_joint
    mark_ll = 0. if np.isfinite(temporal_ll) else np.nan

    if modulated and np.isfinite(temporal_ll):
        joint = _replay(fitted, history, **options)
        mark_ll = joint - temporal_joint

    if np.isfinite(temporal_ll):
        for name, mark in fitted.marks.items():
            if mark.probabilities.ndim == 2:
                mark_ll += _categorical_ll(
                    mark.probabilities,
                    out_of_sample.event_dimensions,
                    out_of_sample.marks[name],
                )

    arrivals, batch_ll = _batch_ll(fitted, out_of_sample)
    hours = float(
        np.sum(
            (out_of_sample.ends - out_of_sample.starts)
            / np.timedelta64(1, "h")
        )
    )

    count = parameter_count(
        fitted,
        calendar=calendar,
        modulate_baseline=modulate_baseline,
    )
    ll = (
        -np.inf
        if np.isneginf(temporal_ll)
        else temporal_ll + mark_ll + batch_ll
    )

    return Evaluation(
        count,
        len(out_of_sample.timestamps),
        arrivals,
        hours,
        float(temporal_ll),
        float(mark_ll),
        batch_ll,
        float(ll),
        None,
        None,
    )
