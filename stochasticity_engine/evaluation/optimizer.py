from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields
from itertools import product
from numbers import Integral
from time import perf_counter
from typing import Annotated, Literal, Self, get_args, get_origin, get_type_hints
from warnings import warn

import numpy as np
import polars as pl

from stochasticity_engine.core._types import RecordsInput
from stochasticity_engine.core.errors import (
    ConvergenceError,
    ConvergenceWarning,
    NoValidModelError,
)
from stochasticity_engine.evaluation.acquisition import next_candidate
from stochasticity_engine.evaluation.metrics import Evaluation
from stochasticity_engine.evaluation.validation import prepare_evaluation_data
from stochasticity_engine.forecast.prediction import Timestamp
from stochasticity_engine.model import TemporalPointProcess
from stochasticity_engine.specifications import Mechanism


def _mechanism_types() -> dict[str, type[Mechanism]]:
    return {
        name: specification
        for name, annotation in get_type_hints(TemporalPointProcess.__init__).items()
        for specification in (get_args(annotation) or (annotation,))
        if isinstance(specification, type) and issubclass(specification, Mechanism)
    }


def _evaluation_columns(out_of_sample: bool = False) -> dict[str, tuple[str, int | None]]:
    columns = {}

    for name, annotation in get_type_hints(Evaluation, include_extras=True).items():
        metadata = get_args(annotation)[1:] if get_origin(annotation) is Annotated else ()

        if out_of_sample and "in_sample" in metadata:
            continue

        column = f"out_of_sample_{name}" if out_of_sample else name
        direction = (
            1 if "maximize" in metadata
            else -1 if "minimize" in metadata
            else None
        )
        columns[name] = column, direction

    return columns


def _objective_directions() -> dict[str, int]:
    return {
        column: direction
        for out_of_sample in (False, True)
        for column, direction in _evaluation_columns(out_of_sample).values()
        if direction is not None
    }


def _evaluation_row(evaluation: Evaluation, out_of_sample: bool = False) -> dict:
    return {
        column: getattr(evaluation, name)
        for name, (column, _) in _evaluation_columns(out_of_sample).items()
    }


def _candidates(
    configurations: Mapping[str, Mapping[str, Mechanism | None]] | Sequence[Mapping[str, Mechanism | None]] | None,
    search_space: Mapping[str, Sequence[Mechanism | None]] | None,
) -> tuple[list[dict[str, Mechanism | None]], np.ndarray]:
    mechanisms = _mechanism_types()

    if (configurations is None) == (search_space is None):
        raise ValueError("Supply exactly one of configurations or search_space.")

    if search_space is not None:
        if set(search_space) - mechanisms.keys():
            raise ValueError("Unknown search-space mechanism.")

        options = [tuple(search_space.get(name, (None,))) for name in mechanisms]
        raw = (dict(zip(mechanisms, values)) for values in product(*options))

    else:
        raw = configurations.values() if isinstance(configurations, Mapping) else configurations

    candidates, encoded = [], []
    levels = [[] for _ in mechanisms]
    seen = set()

    for config in raw:
        if set(config) - mechanisms.keys():
            raise ValueError("Unknown configuration mechanism.")

        normalized = {name: config.get(name) for name in mechanisms}
        codes = []

        for (name, specification), choices in zip(mechanisms.items(), levels):
            value = normalized[name]

            if value is not None and not isinstance(value, specification):
                raise TypeError(f"{name} must be {specification.__name__} or None.")

            if value not in choices:
                choices.append(value)

            codes.append(choices.index(value))

        key = tuple(codes)

        if key not in seen:
            seen.add(key)
            candidates.append(normalized)
            encoded.append(key)

    if not candidates:
        raise ValueError("Provide at least one model configuration.")

    if len({config["batch"] is None for config in candidates}) != 1:
        raise ValueError("Optimize models with identical batch conventions.")

    return candidates, np.asarray(encoded, dtype=np.int64)


def _configuration_row(config: Mapping[str, Mechanism | None]) -> dict:
    # Preserve the established column names and concise labels.
    aliases = {
        ("periodicity", "regularization"): "calendar_regularization",
        ("periodicity", "components"): "calendar_components",
        ("periodicity", "smoothing"): "calendar_smoothing",
        ("latent", "mark_regularization"): "mark_regularization",
    }
    folded = {
        ("excitation", "cross_excitation"), ("latent", "kind"),
        ("batch", "distribution"), ("changepoints", "dates"),
    }
    row = {}

    for name, specification in _mechanism_types().items():
        value = config[name]
        row[name] = None if value is None else type(value).__name__

        for field in fields(specification if value is None else type(value)):
            key = name, field.name
            parameter = None if value is None else getattr(value, field.name)

            if key in folded:
                if parameter is not None and key == ("excitation", "cross_excitation"):
                    parameter = "cross" if parameter else "self"

                elif parameter is not None and key == ("changepoints", "dates"):
                    parameter = [str(t) for t in parameter]

                row[name] = parameter

            else:
                column = aliases.get(key, f"{name}_{field.name}")
                if isinstance(parameter, tuple):
                    parameter = [str(v) if isinstance(v, np.datetime64) else v for v in parameter]

                elif isinstance(parameter, np.datetime64):
                    parameter = str(parameter)

                row[column] = parameter

    return row


class ModelOptimizer:
    def __init__(
        self,
        occurrences: RecordsInput,
        exposure: RecordsInput | None = None,
        *,
        timestamp: str,
        dimension: str | None = None,
        marks: str | Sequence[str] | None = None,
        mark_support: Mapping[str, Sequence[str | int]] | None = None,
        mark_smoothing: float = 0.,
        configurations: Mapping[str, Mapping[str, Mechanism | None]] | Sequence[Mapping[str, Mechanism | None]] | None = None,
        search_space: Mapping[str, Sequence[Mechanism | None]] | None = None,
        method: Literal["grid", "random", "bayesian"] = "grid",
        objective: str = "bic",
        cutoff: Timestamp | None = None,
        test_size: float | None = None,
        max_trials: int | None = None,
        seed: int | None = None,
    ) -> None:
        if method not in ("grid", "random", "bayesian"):
            raise ValueError(f"Unknown search method: {method!r}.")

        directions = _objective_directions()

        if objective not in directions:
            raise ValueError(
                f"Unknown optimization objective: {objective!r}. "
                f"Available objectives: {', '.join(directions)}."
            )

        if objective.startswith("out_of_sample_") and cutoff is None and test_size is None:
            raise ValueError("An out-of-sample objective requires a chronological split.")

        if max_trials is not None and (
            isinstance(max_trials, bool)
            or not isinstance(max_trials, Integral)
            or max_trials < 1
        ):
            raise ValueError("max_trials must be a positive integer or None.")

        self._candidates, self._encoded = _candidates(configurations, search_space)
        self._data = prepare_evaluation_data(
            occurrences, exposure,
            timestamp=timestamp, dimension=dimension, marks=marks,
            cutoff=cutoff, test_size=test_size,
        )
        self._options = {
            "timestamp": timestamp, "dimension": dimension, "marks": marks,
            "mark_support": mark_support, "mark_smoothing": mark_smoothing,
        }
        self._method = method
        self._objective = objective
        self._direction = directions[objective]
        self._max_trials = min(
            len(self._candidates),
            len(self._candidates) if max_trials is None else max_trials,
        )
        self._seed = seed
        self._model: TemporalPointProcess | None = None
        self._results: pl.DataFrame | None = None

    @property
    def model(self) -> TemporalPointProcess:
        if self._model is None:
            raise RuntimeError("No fitted optimal model is available; run() must find a valid configuration.")

        return self._model

    @property
    def results(self) -> pl.DataFrame:
        if self._results is None:
            raise RuntimeError("Call run() to obtain optimization results.")

        return self._results

    def run(self) -> Self:
        self._model = self._results = None
        occurrences, exposure, test_occurrences, test_exposure = self._data
        rng = np.random.default_rng(self._seed)
        remaining = list(range(len(self._candidates)))
        observed, utilities, rows = [], [], []
        best_model, best_utility = None, -np.inf
        evaluation_columns = list(_evaluation_columns().values())

        if test_occurrences is not None:
            evaluation_columns.extend(_evaluation_columns(True).values())

        # Reserve a guided trial when the budget permits at least two observations.
        varying = int(np.count_nonzero(np.ptp(self._encoded, axis=0)))
        initial_points = max(2, min(3 * varying, self._max_trials - 1))

        for _ in range(self._max_trials):
            if self._method == "grid":
                index = remaining[0]

            elif self._method == "random":
                index = int(rng.choice(remaining))

            else:
                index = next_candidate(
                    self._encoded, remaining, observed, utilities, rng,
                    initial_points=initial_points,
                )

            remaining.remove(index)
            config = self._candidates[index]
            t = perf_counter()
            model = TemporalPointProcess(occurrences, exposure, **self._options, **config)
            initialization_seconds = perf_counter() - t
            t = perf_counter()

            try:
                model.fit()

            except ConvergenceError as exc:
                warn(
                    f"Model configuration failed to converge: {config}\n{exc}",
                    ConvergenceWarning,
                    stacklevel=2,
                )
                rows.append({
                    **_configuration_row(config),
                    **dict.fromkeys(column for column, _ in evaluation_columns),
                    "initialization_seconds": initialization_seconds,
                    "fit_seconds": perf_counter() - t,
                    "evaluate_seconds": None,
                    "out_of_sample_evaluate_seconds": None,
                    "iterations": exc.total("nit"),
                    "objective_evaluations": exc.total("nfev"),
                    "gradient_evaluations": exc.total("njev"),
                    "converged": False,
                    "message": str(exc),
                })
                observed.append(index)
                utilities.append(-np.inf)
                continue

            fit_seconds = perf_counter() - t
            t = perf_counter()
            evaluation = model.evaluate()
            evaluate_seconds = perf_counter() - t
            row = {**_configuration_row(config), **_evaluation_row(evaluation)}
            out_of_sample_seconds = None

            if test_occurrences is not None:
                t = perf_counter()
                evaluation = model.evaluate(test_occurrences, test_exposure)
                out_of_sample_seconds = perf_counter() - t
                row.update(_evaluation_row(evaluation, out_of_sample=True))

            result = model.result.temporal.optimization
            row.update({
                "initialization_seconds": initialization_seconds,
                "fit_seconds": fit_seconds,
                "evaluate_seconds": evaluate_seconds,
                "out_of_sample_evaluate_seconds": out_of_sample_seconds,
                "iterations": None if result is None else result.get("nit"),
                "objective_evaluations": None if result is None else result.get("nfev"),
                "gradient_evaluations": None if result is None else result.get("njev"),
                "converged": None if result is None else bool(result.success),
                "message": None if result is None else str(result.message),
            })
            utility = self._direction * row[self._objective]
            rows.append(row)
            observed.append(index)
            utilities.append(utility)

            if np.isfinite(utility) and utility > best_utility:
                best_model, best_utility = model, utility

        # Keep invalid objectives visible but never select them as winners.
        order = sorted(
            range(len(rows)),
            key=lambda i: -utilities[i] if np.isfinite(utilities[i]) else np.inf,
        )
        metric_types = {int: pl.Int64, float: pl.Float64}
        annotations = get_type_hints(Evaluation)
        metric_schema = {
            column: metric_types[dtype]
            for out_of_sample in (False, True)
            if not out_of_sample or test_occurrences is not None
            for name, (column, _) in _evaluation_columns(out_of_sample).items()
            for dtype in (get_args(annotations[name]) or (annotations[name],))
            if dtype in metric_types
        }
        self._results = pl.DataFrame(
            [rows[i] for i in order],
            infer_schema_length=None,
            schema_overrides={
                **metric_schema,
                "evaluate_seconds": pl.Float64,
                "periodicity": pl.String, "calendar_regularization": pl.Float64,
                "calendar_components": pl.List(pl.String), "calendar_smoothing": pl.Float64,
                "trend_regularization": pl.Float64,
                **{
                    name: dtype
                    for name, dtype in (
                        ("trend_degree", pl.Int64),
                        ("trend_rate", pl.Float64),
                        ("trend_tolerance", pl.Float64),
                    )
                    if any(name in row for row in rows)
                },
                "changepoints_effect": pl.String, "changepoints_regularization": pl.Float64,
                "trend": pl.String, "excitation": pl.String, "latent": pl.String,
                "latent_states": pl.Int64, "latent_modulates": pl.List(pl.String),
                "mark_regularization": pl.Float64, "latent_maxiter": pl.Int64,
                "batch": pl.String, "batch_support": pl.List(pl.Int64),
                "batch_smoothing": pl.Float64, "changepoints": pl.List(pl.String),
                "out_of_sample_evaluate_seconds": pl.Float64,
                "iterations": pl.Int64, "objective_evaluations": pl.Int64,
                "gradient_evaluations": pl.Int64, "converged": pl.Boolean,
                "message": pl.String,
            },
        )
        self._model = best_model

        if best_model is None:
            raise NoValidModelError(
                f"No evaluated configuration has a finite {self._objective!r}.",
                results=self._results,
            )

        return self
