from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, TypeAlias

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import xarray as xr
from plotly.graph_objects import Figure

from stochasticity_engine.core._types import SummarySection
from stochasticity_engine.core.outputs import Forecast, ModelSummary

PlotValues: TypeAlias = Sequence[Any] | np.ndarray
PlotSelection: TypeAlias = str | Sequence[str]
FigureBuilders: TypeAlias = Mapping[str, Callable[[], Figure]]

MAGMA_INFERNO = (
    "#180f3d", "#350f63", "#51127c", "#752080", "#982d80",
    "#b83370", "#ce375c", "#df4144", "#ed5030", "#f77332", "#ff963e",
)


def _selected(
    names: Iterable[str],
    selection: PlotSelection | None,
) -> tuple[str, ...]:
    selected = (
        tuple(names)
        if selection is None
        else (selection,)
        if isinstance(selection, str)
        else tuple(selection)
    )

    if unknown := set(selected) - set(names):
        available = ", ".join(map(repr, names))

        raise ValueError(
            f"Unknown plots: {sorted(unknown)}.\n"
            f"Available plots: {available}."
        )

    return selected


def _figures(
    builders: FigureBuilders,
    selection: PlotSelection | None,
    show: bool,
) -> dict[str, Figure]:
    figures = {}

    for name in _selected(builders, selection):
        figure = builders[name]()
        figure.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1a1a1a",
            plot_bgcolor="#1a1a1a",
            font_color="#E6E6E6",
        )
        figures[name] = figure

        if show:
            figure.show()

    return figures


def _bar(
    x: PlotValues,
    y: PlotValues,
    title: str,
    x_title: str | None,
    y_title: str,
    *,
    probability: bool = False,
) -> Figure:
    figure = go.Figure(go.Bar(x=list(x), y=y, marker_color="#818cf8"))
    figure.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title)

    if probability:
        figure.update_yaxes(tickformat=".0%", range=[0, 1])

    return figure


def _heatmap(
    x: PlotValues,
    y: PlotValues,
    z: np.ndarray,
    title: str,
    x_title: str,
    y_title: str,
    *,
    probability: bool = False,
) -> Figure:
    figure = go.Figure(go.Heatmap(
        x=list(x),
        y=list(y),
        z=z,
        colorscale=(
            [
                (0., "#000000"),
                *zip(np.linspace(1e-10, 1., len(MAGMA_INFERNO)), MAGMA_INFERNO),
            ]
            if probability
            else list(MAGMA_INFERNO)
        ),
        zmin=0 if probability else None,
        zmax=1 if probability else None,
        colorbar={"tickformat": ".1%"} if probability else None,
    ))

    return figure.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
    )


def _lines(
    data: xr.DataArray,
    dimension: str,
    title: str,
    y_title: str,
    *,
    probability: bool = False,
    step: bool = False,
) -> Figure:
    figure = go.Figure()

    for index, label in enumerate(data[dimension].values):
        figure.add_scatter(
            x=data["time"].values,
            y=data.isel({dimension: index}).values,
            name="" if label is None else str(label),
            showlegend=label is not None,
            mode="lines",
            hovertemplate="%{y}<extra></extra>" if label is None else None,
            line_shape="hv" if step else "linear",
            line_width=3,
            line_color=px.colors.qualitative.Dark24[index % len(
                px.colors.qualitative.Dark24,
            )],
        )

    figure.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title=y_title,
        hovermode="x unified",
    )

    if probability:
        figure.update_yaxes(tickformat=".0%", range=[0, 1])

    return figure


def _style_pmf(figure: Figure, counts: np.ndarray, title: str) -> Figure:
    figure.update_traces(
        marker_color="#818cf8",
        texttemplate="%{y:.2%}",
        textposition="outside",
        textangle=0,
        cliponaxis=False,
        hovertemplate=(
            "Occurrence Count: %{x}<br>"
            "Probability: %{y:.4%}<extra></extra>"
        ),
    )
    figure.update_xaxes(
        dtick=1,
        tick0=0,
        showgrid=False,
        range=[-.5, int(counts[-1]) + .5],
    )
    figure.update_yaxes(range=[0, 1.1], tickformat=".0%")

    return figure.update_layout(
        title=title,
        xaxis_title="Occurrence Count",
        yaxis_title="Probability",
        bargap=.5,
        showlegend=False,
    )


def _pmf(data: xr.DataArray, title: str) -> Figure:
    counts = data["count"].values
    figure = go.Figure(go.Bar(x=counts, y=data.values))

    return _style_pmf(figure, counts, title)


def _hourly_pmf(data: xr.DataArray) -> Figure:
    counts = data["count"].values
    records = (
        data.transpose("hour", "count")
        .to_dataframe(name="probability")
        .reset_index()
    )
    records["hour"] = records["hour"].dt.strftime("%Y-%m-%d %H:%M")
    figure = px.bar(
        records,
        x="count",
        y="probability",
        animation_frame="hour",
        animation_group="count",
        color_discrete_sequence=["#818cf8"],
        labels={"hour": "Forecast Hour"},
    )

    if figure.frames:
        animation = figure.layout.updatemenus[0].buttons[0].args[1]
        animation["transition"]["duration"] = 0
        animation["frame"]["duration"] = max(1, 10_000 // len(figure.frames))
        animation["frame"]["redraw"] = True

    return _style_pmf(figure, counts, "Hourly Probability Mass Function")


def _cdf(data: xr.DataArray) -> Figure:
    figure = go.Figure()
    figure.add_scatter(
        x=data.time.values,
        y=data.values,
        name="Occurrence Probability",
        mode="lines",
        line_color="#B84886",
        line_width=3,
        hovertemplate="%{y:.4%}<extra>CDF</extra>",
    )
    figure.add_scatter(
        x=data.time.values,
        y=1 - data.values,
        name="Survival Probability",
        mode="lines",
        line_color="#81c8f8",
        line_width=3,
        hovertemplate="%{y:.4%}<extra>Survival</extra>",
    )
    figure.update_yaxes(tickformat=".0%", range=[0, 1])

    return figure.update_layout(
        title="Cumulative Distribution and Survival Functions",
        xaxis_title="Time",
        yaxis_title="Probability",
        hovermode="x unified",
    )


def plot_forecast(
    forecast: Forecast,
    output: str | Sequence[str] | None = None,
    *,
    show: bool = True,
) -> dict[str, Figure]:
    builders = {
        "pmf": lambda: _pmf(forecast.pmf, "Probability Mass Function"),
        "hourly_pmf": lambda: _hourly_pmf(forecast.hourly_pmf),
        "cdf": lambda: _cdf(forecast.cdf),
        "arrival_intensity": lambda: _lines(
            forecast.arrival_intensity, "dimension",
            "Forecasted Arrival Intensity",
            "Intensity (arrivals/hour)",
            step=True,
        ),
        "intensity": lambda: _lines(
            forecast.intensity, "dimension",
            "Forecasted Occurrence Intensity",
            "Intensity (occurrences/hour)",
            step=True,
        ),
    }

    for name, distribution in forecast.mark_distribution.items():
        builders[f"mark_distribution:{name}"] = lambda d=distribution, n=name: _forecast_marks(d, n,)

    return _figures(builders, output, show)


def _forecast_marks(data: xr.DataArray, name: str) -> Figure:
    categories = list(map(str, data["category"].values))
    dimensions = data["dimension"].values.tolist()
    title = f"Mark Distribution of Next Occurrence: {name}"

    if dimensions == [None]:
        return _bar(
            categories, data.values[0], title, "Category", "Probability",
            probability=True,
        )

    return _heatmap(
        categories, list(map(str, dimensions)), data.values,
        title, "Category", "Dimension",
        probability=True,
    ).update_xaxes(type="category")


def _baseline(table: SummarySection) -> Figure:
    figure = go.Figure()
    univariate = table["dimension"] == [None]
    dimensions = [""] if univariate else list(map(str, table["dimension"]))
    figure.add_bar(
        x=dimensions,
        y=table["empirical_arrival_rate"],
        name="Empirical",
    )
    figure.add_bar(
        x=dimensions,
        y=table["baseline_arrival_rate"],
        name="Fitted reference",
    )

    return figure.update_layout(
        title="Baseline arrival rates",
        barmode="group",
        xaxis_title=None if univariate else "Dimension",
        xaxis_showticklabels=not univariate,
        yaxis_title="Arrivals/hour",
    )


def _distribution(
    table: SummarySection,
    title: str,
    category: str,
) -> Figure:
    categories = list(dict.fromkeys(table[category]))
    c = len(categories)

    dimensions = table["dimension"][::c]
    univariate = all(label is None for label in dimensions)
    probabilities = (
        np.where(table["estimated"], table["probability"], np.nan)
        .reshape(-1, c)
    )
    categories = list(map(str, categories))
    x_title = category.replace("_", " ").title()

    if "state" in table:
        states = table["state"][::c]
        labels = [
            f"State {state}" if univariate else f"State {state} · {label}"
            for state, label in zip(states, dimensions)
        ]

    elif univariate:
        return _bar(
            categories, probabilities[0], title, x_title, "Probability",
            probability=True,
        )

    else:
        labels = list(map(str, dimensions))

    return _heatmap(
        categories, labels, probabilities,
        title, x_title, "State" if univariate else "Dimension/state",
        probability=True,
    )


def _excitation(table: SummarySection) -> Figure:
    sources = list(dict.fromkeys(table["source"]))
    targets = list(dict.fromkeys(table["target"]))
    matrix = np.zeros((len(targets), len(sources)))

    for source, target, value in zip(
        table["source"],
        table["target"],
        table["offspring_arrivals_per_arrival"],
    ):
        matrix[targets.index(target), sources.index(source)] = value

    if sources == [None]:
        return _bar(
            [""], matrix.ravel(), "Effective branching ratio", None,
            "Expected offspring arrivals per arrival",
        ).update_xaxes(showticklabels=False)

    return _heatmap(
        list(map(str, sources)), list(map(str, targets)), matrix,
        "Effective branching matrix", "Source", "Target",
    )


def plot_summary(
    summary: ModelSummary,
    section: str | Sequence[str] | None = None,
    *,
    show: bool = True,
) -> dict[str, Figure]:
    sections = summary.sections
    builders = {
        "Baseline Parameters": lambda: _baseline(
            sections["Baseline Parameters"],
        ),
    }

    for name, column in (
        ("Weekday Effects", "weekday"),
        ("Hourly Effects", "hour"),
        ("Weekly Hour Effects", "weekhour"),
        ("Monthly Effects", "month"),
        ("Changepoint Level Effects", "changepoint"),
        ("Changepoint Effects", "regime_start"),
    ):
        if name in sections:
            table = sections[name]
            builders[name] = lambda t=table, n=name, c=column: _bar(
                t[c],
                t["multiplier"],
                n,
                c.replace(
                    "_",
                    " ",
                ).title(),
                "Multiplier",
            )

    if "Excitation Parameters" in sections:
        builders["Excitation Parameters"] = lambda: _excitation(
            sections["Excitation Parameters"],
        )

    if "Latent Baseline Rates" in sections:
        table = sections["Latent Baseline Rates"]
        dimensions = list(dict.fromkeys(table["dimension"]))
        states = list(dict.fromkeys(table["state"]))
        rates = table["baseline_arrival_rate"].reshape(
            len(states), len(dimensions),
        )

        if dimensions == [None]:
            builders["Latent Baseline Rates"] = lambda s=states, r=rates: _bar(
                s, r[:, 0], "Latent baseline rates", "State", "Arrivals/hour",
            )

        else:
            builders["Latent Baseline Rates"] = (
                lambda d=dimensions, s=states, r=rates: _heatmap(
                    list(map(str, d)), s, r,
                    "Latent baseline rates (arrivals/hour)",
                    "Dimension", "State",
                )
            )

    if "Transition Rates" in sections:
        table = sections["Transition Rates"]
        states = list(dict.fromkeys(table["source_state"]))
        q = table["generator_per_hour"].reshape(len(states), len(states))
        builders["Transition Rates"] = lambda: _heatmap(
            states, states, q, "CTMC generator", "Target state", "Source state",
        )

    if summary.filtered_states is not None:
        builders["Filtered States"] = lambda: _lines(
            summary.filtered_states,
            "state",
            "Filtered latent-state probabilities",
            "Probability",
            probability=True,
        )

    for name, table in sections.items():
        if name.startswith(
            "Mark Distribution:",
        ) or name == "Batch Distribution":
            category = (
                "batch_size"
                if name == "Batch Distribution"
                else "category"
            )
            builders[name] = lambda t=table, n=name, c=category: _distribution(
                t,
                n,
                c,
            )

    return _figures(builders, section, show)
