from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING, Annotated, NamedTuple

import numpy as np
import polars as pl
import xarray as xr

from stochasticity_engine.core._types import SummarySection

if TYPE_CHECKING:
    from plotly.graph_objects import Figure


class Forecast(NamedTuple):
    """
    Probabilistic forecast conditional on the fitted process and history.

    Attributes
    ----------
    pmf : xarray.DataArray
        Aggregate occurrence count probabilities over the forecast horizon,
        indexed by count.
    hourly_pmf : xarray.DataArray
        Aggregate occurrence count probabilities for individual hourly bins
        (possibly partial at the endpoints), indexed by hour and count.
    cdf : xarray.DataArray
        Probability of at least one arrival strictly before each forecast
        time, measured from the requested start. Paths without an arrival
        contribute zero throughout the horizon.
    arrival_intensity : xarray.DataArray
        Expected arrivals per hour, indexed by time and dimension.
    intensity : xarray.DataArray
        Expected individual occurrences per hour, indexed by time and
        dimension, incorporating expected batch sizes.
    mark_distribution : dict of str to xarray.DataArray
        For each mark, the joint predictive probability of the first arrival's
        dimension and mark category, conditional on an arrival in the horizon.
        Arrays have dimensions (dimension, category) and sum to one jointly;
        values are NaN if no simulated trajectory contains an arrival.
    n_simulations : int
        Number of simulated trajectories used for probabilistic aggregation.
    """

    pmf: xr.DataArray
    hourly_pmf: xr.DataArray
    cdf: xr.DataArray
    arrival_intensity: xr.DataArray
    intensity: xr.DataArray
    mark_distribution: dict[str, xr.DataArray]
    n_simulations: int

    def plot(
        self,
        output: str | Sequence[str] | None = None,
        *,
        show: bool = True,
    ) -> dict[str, Figure]:
        """
        Construct interactive figures for selected forecast quantities.

        Parameters
        ----------
        output : str, sequence of str or None, default=None
            Output names: "pmf", "hourly_pmf", "cdf", "arrival_intensity",
            "intensity" and "mark_distribution:<name>" for each fitted mark.
            None selects all available outputs.
        show : bool, default=True
            Display the generated figures immediately if True.

        Returns
        -------
        dict of str to plotly.graph_objects.Figure
            Figures keyed by output name, whether displayed or not.

        Notes
        -----
        Requires the optional ``plot`` extra.
        """
        from stochasticity_engine.utilities.visualization import plot_forecast

        return plot_forecast(self, output, show=show)


class Evaluation(NamedTuple):
    """
    Statistical evaluation of a fitted temporal point process.

    Attributes
    ----------
    n_parameters : int
        Nominal number of fitted parameters; not an effective degrees-of-
        freedom estimate under regularization.
    n_occurrences : int
        Number of individual occurrence records in the evaluation period.
    n_arrivals : int
        Number of arrivals, accounting for batch grouping when enabled.
    exposure_hours : float
        Total observation exposure in hours, summed across dimensions.
    temporal_log_likelihood : float
        Temporal log-likelihood contribution.
    mark_log_likelihood : float
        Categorical mark log-likelihood contribution.
    batch_log_likelihood : float
        Batch-size log-likelihood contribution; zero without batch arrivals.
    log_likelihood : float
        Sum of temporal, mark and batch log-likelihoods, excluding penalties.
    aic, bic : float or None
        In-sample information criteria. BIC uses the arrival count as the
        sample size. Both are None for out-of-sample evaluation.
    """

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


@dataclass(frozen=True, repr=False)
class ModelSummary:
    """
    Structured statistical and parameter summary of a fitted process.

    Attributes
    ----------
    sections : dict of str to dict
        Named statistical and mechanism-specific parameter sections.
        Available sections depend on the fitted configuration.
    filtered_states : xarray.DataArray or None
        Filtered latent-state probabilities indexed by time and state,
        or None when latent-state modulation is disabled.
    """

    sections: dict[str, SummarySection]
    filtered_states: xr.DataArray | None = None

    @property
    def tables(self) -> dict[str, pl.DataFrame]:
        """Return the summary sections as named Polars DataFrames."""

        return {
            name: _table(name, values)
            for name, values in self.sections.items()
        }

    def __repr__(self) -> str:
        return "\n\n".join(
            f"{name}\n{table}"
            for name, table in self.tables.items()
        )

    def _repr_html_(self) -> str:
        return "\n".join(
            f"<h4>{escape(name)}</h4>{table._repr_html_()}"
            for name, table in self.tables.items()
        )

    def plot(
        self,
        section: str | Sequence[str] | None = None,
        *,
        show: bool = True,
    ) -> dict[str, Figure]:
        """
        Construct interactive figures for selected plottable summary sections.

        Parameters
        ----------
        section : str, sequence of str or None, default=None
            Names of available plottable sections, such as "Baseline Parameters",
            "Excitation Parameters" or "Filtered States". None selects all
            available figures. Not every tabular section has a corresponding plot.
        show : bool, default=True
            Display the generated figures immediately if True.

        Returns
        -------
        dict of str to plotly.graph_objects.Figure
            Figures keyed by section name, whether displayed or not.

        Notes
        -----
        Requires the optional ``plot`` extra.
        """
        from stochasticity_engine.utilities.visualization import plot_summary

        return plot_summary(self, section, show=show)


def _distribution_table(values: SummarySection, category: str) -> pl.DataFrame:
    categories = list(dict.fromkeys(values[category]))
    n_categories = len(categories)
    indices = (
        ("state", "dimension")
        if "state" in values
        else ("dimension",)
    )
    probabilities = values["probability"].reshape(-1, n_categories)

    if all(
        label is None
        for label in values["dimension"]
    ):
        indices = tuple(
            name for name in indices
            if name != "dimension"
        )

    return pl.DataFrame({
        **{
            name: values[name][::n_categories]
            for name in indices
        },
        "estimated": values["estimated"][::n_categories],
        **{
            f"{category}: {label}": probabilities[:, i]
            for i, label in enumerate(categories)
        },
    })


def _excitation_table(values: SummarySection) -> pl.DataFrame:
    targets = list(dict.fromkeys(values["target"]))
    sources = list(dict.fromkeys(values["source"]))
    parameters = (
        "amplitude_per_hour",
        "offspring_arrivals_per_occurrence",
        "offspring_arrivals_per_arrival",
    )

    if sources == [None]:
        return pl.DataFrame({
            "parameter": list(parameters),
            "value": [values[name][0] for name in parameters],
        })

    if len(values["source"]) == len(sources):
        # Self-excitation only has diagonal parameters.
        return pl.DataFrame({
            "parameter": list(parameters),
            **{
                f"source: {label}": [values[name][i] for name in parameters]
                for i, label in enumerate(sources)
            },
        })

    matrices = np.zeros((len(parameters), len(targets), len(sources)))
    rows = {label: i for i, label in enumerate(targets)}
    cols = {label: i for i, label in enumerate(sources)}

    for i, name in enumerate(parameters):
        for source, target, value in zip(
            values["source"], values["target"], values[name],
        ):
            matrices[i, rows[target], cols[source]] = value

    return pl.DataFrame({
        "parameter": np.repeat(parameters, len(targets)),
        "target": targets * len(parameters),
        **{
            f"source: {label}": matrices[:, :, i].ravel()
            for i, label in enumerate(sources)
        },
    })


def _table(name: str, values: SummarySection) -> pl.DataFrame:
    if name in ("Weekday Effects", "Hourly Effects"):
        labels = values[
            "weekday" if name == "Weekday Effects" else "hour"
        ]

        return pl.DataFrame({
            "parameter": ["coefficient", "multiplier"],
            **{
                label: [coefficient, multiplier]
                for label, coefficient, multiplier in zip(
                    labels, values["coefficient"], values["multiplier"],
                )
            },
        })

    if name == "Excitation Parameters":
        return _excitation_table(values)

    if name.startswith("Mark Distribution:"):
        return _distribution_table(values, "category")

    if name == "Batch Distribution":
        return _distribution_table(values, "batch_size")

    if name == "Latent Baseline Rates":
        dimensions = list(dict.fromkeys(values["dimension"]))
        rates = values["baseline_arrival_rate"].reshape(-1, len(dimensions))

        if dimensions == [None]:
            return pl.DataFrame({
                "state": values["state"],
                "baseline_arrival_rate": rates[:, 0],
            })

        return pl.DataFrame({
            "state": values["state"][::len(dimensions)],
            **{
                f"dimension: {label}": rates[:, i]
                for i, label in enumerate(dimensions)
            },
        })

    if all(
        isinstance(v, (list, tuple, np.ndarray))
        for v in values.values()
    ):
        return pl.DataFrame({
            key: value for key, value in values.items()
            if key != "dimension"
            or any(label is not None for label in value)
        })

    # Scalar statistics share a heterogeneous value column without rounding.
    return pl.DataFrame({
        "statistic": list(values),
        "value": pl.Series(
            "value", list(values.values()),
            dtype=pl.Object
        ),
    })
