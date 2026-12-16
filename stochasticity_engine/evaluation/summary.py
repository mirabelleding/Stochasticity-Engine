from __future__ import annotations

from calendar import day_abbr
from collections.abc import Iterable, Sequence

import numpy as np
import xarray as xr

from stochasticity_engine.core._types import DimensionLabels, SummarySection
from stochasticity_engine.core.outputs import ModelSummary
from stochasticity_engine.evaluation.metrics import evaluate_fit
from stochasticity_engine.inference.fit import ProcessFit
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.mechanisms.baseline import (
    CALENDAR_SIZES,
    parameter_slices,
)
from stochasticity_engine.mechanisms.computation import spectral_radius
from stochasticity_engine.mechanisms.latent import stationary_distribution
from stochasticity_engine.mechanisms.trend import NonlinearTrend


def _effects(
    labels: Iterable[object],
    coefficients: np.ndarray,
    name: str,
) -> SummarySection:
    return {
        name: list(labels),
        "coefficient": coefficients,
        "multiplier": np.exp(coefficients),
    }


def _mark_table(
    dimensions: DimensionLabels,
    categories: tuple[str, ...],
    probabilities: np.ndarray,
) -> SummarySection:
    d, c = len(dimensions), len(categories)
    rows = {
        "dimension": [
            label
            for label in dimensions
            for _ in categories
        ],
        "category": list(categories) * d,
    }

    if probabilities.ndim == 3:
        states = probabilities.shape[0]
        rows = {
            "state": np.repeat(np.arange(states), d * c),
            **{
                name: values * states
                for name, values in rows.items()
            },
        }

    return {
        **rows,
        "probability": probabilities.ravel(),
        "estimated": np.repeat(probabilities.sum(axis=-1).ravel() > 0, c),
    }


def _excitation_sections(
    fitted: ProcessFit,
    mean_sizes: np.ndarray,
) -> dict[str, dict]:
    temporal = fitted.temporal
    alpha, beta = temporal.alpha, temporal.beta
    branching = alpha / beta
    effective = branching * mean_sizes
    cross = alpha.ndim == 2
    dimensions = list(fitted.dimensions)
    n_dimensions = len(dimensions)
    rho = (
        spectral_radius(effective)
        if cross
        else float(effective.max())
    )
    # Branching columns are source dimensions; rows are targets.
    sources = dimensions * n_dimensions if cross else dimensions
    targets = (
        [
            target
            for target in dimensions
            for _ in dimensions
        ]
        if cross
        else dimensions
    )

    return {
        "Excitation Statistics": {
            "cross_excitation": cross,
            "decay_rate_per_hour": beta,
            "half_life_hours": np.log(2) / beta,
            "effective_spectral_radius": rho,
        },
        "Excitation Parameters": {
            "source": sources,
            "target": targets,
            "amplitude_per_hour": alpha.ravel(),
            "offspring_arrivals_per_occurrence": branching.ravel(),
            "offspring_arrivals_per_arrival": effective.ravel(),
        },
    }


def build_summary(
    fitted: ProcessFit,
    *,
    observation_start: np.datetime64,
    event_counts: np.ndarray,
    arrival_counts: np.ndarray,
    exposure_hours: np.ndarray,
    calendar: bool = False,
    trend: bool = False,
    changepoints: Sequence[np.datetime64] = (),
    modulate_baseline: bool = False,
    mark_smoothing: float = 0.,
) -> ModelSummary:
    temporal = fitted.temporal
    latent = isinstance(temporal, LatentFit)
    excitation = getattr(temporal, "alpha", None) is not None

    metrics = evaluate_fit(
        fitted, float(exposure_hours.sum()),
        calendar=calendar,
        modulate_baseline=modulate_baseline,
    )
    mean_sizes = (
        np.ones(len(arrival_counts))
        if fitted.batch is None
        else fitted.batch.mean_sizes
    )
    baseline = {
        "dimension": list(fitted.dimensions),
        "occurrences": event_counts,
        "arrivals": arrival_counts,
        "exposure_hours": exposure_hours,
        "empirical_occurrence_rate": event_counts / exposure_hours,
        "empirical_arrival_rate": arrival_counts / exposure_hours,
        "baseline_arrival_rate": temporal.rates,
    }

    if fitted.batch is not None:
        baseline["mean_batch_size"] = np.where(
            arrival_counts > 0, mean_sizes, np.nan,
        )

    sections = {
        "Model Statistics": {
            "observation_start": observation_start,
            "observation_end": fitted.observation_end,
            "n_dimensions": len(fitted.dimensions),
            "calendar": calendar,
            "trend": trend,
            "excitation": excitation,
            "latent_states": len(temporal.multipliers) if latent else 0,
            "batch_arrivals": fitted.batch is not None,
            "n_changepoints": len(changepoints),
            "mark_smoothing": mark_smoothing,
            **metrics._asdict(),
        },
        "Baseline Parameters": baseline,
    }
    design = fitted.baseline_design
    params = temporal.params

    if design is not None:
        names = {
            "weekday": "Weekday Effects",
            "hour": "Hourly Effects",
            "weekhour": "Weekly Hour Effects",
            "month": "Monthly Effects",
        }
        cursor = 0

        for component in design.components:
            stop = cursor + CALENDAR_SIZES[component]
            labels = [
                label for _, label in design.labels[cursor:stop]
            ]
            sections[names[component]] = _effects(
                labels,
                params[cursor:stop],
                component,
            )
            cursor = stop

        for group, name in (("trend", "Trend Parameters"),
                            ("level change", "Changepoint Level Effects"),
                            ("slope change", "Changepoint Slope Changes")):
            indices = [
                i for i, (kind, _) in enumerate(design.labels)
                if kind == group
            ]

            if indices:
                labels = [design.labels[i][1] for i in indices]
                coefficients = params[indices]

                if group == "level change":
                    sections[name] = _effects(
                        labels,
                        coefficients,
                        "changepoint",
                    )

                elif group == "trend" and isinstance(
                    design.trend,
                    NonlinearTrend,
                ):
                    sections[name] = {
                        "parameter": labels,
                        "scaled_coefficient": coefficients,
                    }

                else:
                    slopes = coefficients / design.scale
                    sections[name] = {
                        "parameter": labels,
                        "scaled_coefficient": coefficients,
                        "log_slope_per_hour": slopes,
                        "hourly_multiplier": np.exp(slopes),
                    }

        sections["Model Statistics"]["trend_form"] = (
            None if design.trend is None
            else type(design.trend).__name__
        )
        sections["Model Statistics"]["changepoint_effect"] = (
            None if design.changepoints is None
            else design.changepoints.effect
        )
        sections["Model Statistics"]["trend_scale_hours"] = design.scale

        if isinstance(design.trend, NonlinearTrend):
            indices = [
                i for i, (group, _) in enumerate(design.labels)
                if group == "trend"
            ]
            statistics = sections["Model Statistics"]
            statistics["trend_tolerance"] = design.trend.tolerance
            statistics["trend_log_error_bound"] = (
                design.trend.tolerance * np.abs(params[indices]).sum()
            )

            if hasattr(design.trend, "rate"):
                statistics["trend_rate"] = design.trend.rate

            else:
                statistics["trend_degree"] = design.trend.degree

    else:
        cal, tr, cp = parameter_slices(
            calendar, trend, len(changepoints)
        )
        params = temporal.params

        if calendar:
            effects = params[cal]
            sections["Weekday Effects"] = _effects(
                day_abbr,
                effects[:7],
                "weekday",
            )
            sections["Hourly Effects"] = _effects(
                [f"{h:02d}:00" for h in range(24)],
                effects[7:], "hour",
            )

        if trend:
            slope = float(params[tr][0] / temporal.trend_scale_hours)
            sections["Trend Parameters"] = {
                "origin": temporal.origin,
                "scale_hours": temporal.trend_scale_hours,
                "scaled_coefficient": float(params[tr][0]),
                "log_slope_per_hour": slope,
                "hourly_multiplier": float(np.exp(slope)),
            }

        if len(changepoints):
            sections["Changepoint Effects"] = _effects(
                [str(temporal.origin), *map(str, changepoints)],
                np.r_[0., params[cp]], "regime_start",
            )

    if excitation:
        sections.update(
            _excitation_sections(fitted, mean_sizes)
        )

    filtered = None

    if latent:
        q = temporal.generator
        states = np.arange(len(q))
        stationary = stationary_distribution(q)
        sections["Latent State Parameters"] = {
            "state": states,
            "baseline_multiplier": temporal.multipliers,
            "stationary_probability": stationary,
            "terminal_filtered_probability": temporal.filtered_states[-1],
            "expected_holding_hours": -1 / np.diag(q),
        }
        sections["Transition Rates"] = {
            "source_state": np.repeat(states, len(states)),
            "target_state": np.tile(states, len(states)),
            "generator_per_hour": q.ravel(),
        }
        sections["Latent Baseline Rates"] = {
            "state": np.repeat(states, len(fitted.dimensions)),
            "dimension": list(fitted.dimensions) * len(states),
            "baseline_arrival_rate": (
                temporal.multipliers[:, None] * temporal.rates
            ).ravel(),
        }
        filtered = xr.DataArray(
            temporal.filtered_states,
            dims=("time", "state"),
            coords={
                "time": temporal.timestamps,
                "state": states,
            },
            name="filtered_probability",
        )

    for name, mark in fitted.marks.items():
        sections[f"Mark Distribution: {name}"] = _mark_table(
            fitted.dimensions,
            mark.categories,
            mark.probabilities,
        )

    if fitted.batch is not None:
        batch = fitted.batch
        categories = tuple(batch.sizes)
        probabilities = batch.probabilities

        if batch.distribution != "empirical":
            # Show the omitted mass without truncating the fitted distribution.
            categories = (*categories, "Other sizes")
            probabilities = np.column_stack((
                probabilities,
                np.maximum(0., 1 - probabilities.sum(axis=1)),
            ))
            parameter = (
                "success_probability"
                if batch.distribution == "geometric"
                else "excess_mean"
            )
            sections["Batch Parameters"] = {
                "dimension": list(fitted.dimensions),
                "distribution": [batch.distribution] * len(fitted.dimensions),
                parameter: batch.parameter,
                "mean_batch_size": mean_sizes,
            }

        table = _mark_table(
            fitted.dimensions,
            categories,
            probabilities,
        )
        table["batch_size"] = table.pop("category")
        sections["Batch Distribution"] = table

    result = temporal.optimization
    sections["Optimization Diagnostics"] = (
        {"method": "Analytical"}
        if result is None
        else {
            "method": (
                "SLSQP"
                if excitation and temporal.alpha.ndim == 2
                else "L-BFGS-B"
            ),
            "optimization_dimensions": result.x.size,
            "objective": float(result.fun),
            "iterations": result.nit,
            "objective_evaluations": result.nfev,
            "gradient_evaluations": result.get("njev"),
            "converged": bool(result.success),
            "message": str(result.message),
        }
    )

    return ModelSummary(sections, filtered)
