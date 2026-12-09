import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from stochasticity_engine import ModelSummary, TemporalPointProcess
from stochasticity_engine.analysis.summary import build_summary
from stochasticity_engine.forecast.prediction import predict_process
from stochasticity_engine.inference.deterministic import DeterministicFit
from stochasticity_engine.inference.hawkes import HawkesFit
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.inference.process import MarkDistribution, ProcessFit
from stochasticity_engine.mechanisms.batch import BatchFit

ORIGIN = np.datetime64("2026-01-05T00:00", "us")
END = ORIGIN + np.timedelta64(10, "h")


def summary(temporal, *, batch=None, marks=None, **options):
    counts = np.array([8, 4])
    arrivals = np.array([4, 4]) if batch is not None else counts
    fitted = ProcessFit(
        ("a", "b"), END, 12, int(arrivals.sum()),
        temporal, marks or {}, batch, 0.,
    )
    return build_summary(
        fitted, observation_start=ORIGIN,
        event_counts=counts, arrival_counts=arrivals,
        exposure_hours=np.array([10., 5.]), **options,
    )


def test_baseline_summary():
    temporal = DeterministicFit(np.array([.8, .8]), np.empty(0), -12., ORIGIN, 1., None)
    result = summary(temporal)
    assert isinstance(result, ModelSummary)
    assert result.sections["Model Statistics"]["aic"] == 28.
    assert result.sections["Model Statistics"]["exposure_hours"] == 15.
    np.testing.assert_allclose(result.sections["Baseline Parameters"]["empirical_arrival_rate"], [.8, .8])
    assert result.sections["Optimization Diagnostics"]["method"] == "Analytical"
    assert result.filtered_states is None


def test_calendar_trend_changepoint():
    params = np.r_[np.arange(31) / 10, .5, -.7]
    temporal = DeterministicFit(np.array([.8, .8]), params, -12., ORIGIN, 10., None)
    cut = ORIGIN + np.timedelta64(5, "h")
    result = summary(temporal, calendar=True, trend=True, changepoints=(cut,))
    np.testing.assert_allclose(result.sections["Weekday Effects"]["coefficient"], params[:7])
    np.testing.assert_allclose(result.sections["Hourly Effects"]["multiplier"], np.exp(params[7:31]))
    assert result.sections["Trend Parameters"]["log_slope_per_hour"] == .05
    np.testing.assert_allclose(result.sections["Changepoint Effects"]["multiplier"], np.exp([0., -.7]))


@pytest.mark.parametrize("cross", (False, True))
def test_batch_adjusted_branching(cross):
    alpha = np.array([[.1, .2], [.3, .1]]) if cross else np.array([.1, .2])
    temporal = HawkesFit(np.array([.4, .8]), np.empty(0), alpha, 1., -10., np.zeros(2), ORIGIN, 1., None)
    batch = BatchFit(np.array([1, 2]), np.array([[0., 1.], [1., 0.]]), 0.)
    result = summary(temporal, batch=batch)
    table = result.sections["Excitation Parameters"]
    expected = alpha * [2., 1.]
    np.testing.assert_allclose(table["offspring_arrivals_per_arrival"], expected.ravel())
    rho = np.max(np.abs(np.linalg.eigvals(expected))) if cross else expected.max()
    assert result.sections["Excitation Statistics"]["effective_spectral_radius"] == pytest.approx(rho)
    assert result.sections["Excitation Statistics"]["half_life_hours"] == pytest.approx(np.log(2))


def test_latent_and_mark_summary():
    q = np.array([[-.1, .1], [.2, -.2]])
    probabilities = np.array([[[.2, .8], [.3, .7]], [[.6, .4], [.1, .9]]])
    optimizer = OptimizeResult(x=np.zeros(4), fun=10., nit=2, nfev=3, njev=3, success=True, message="ok")
    temporal = LatentFit(
        np.array([.4, .8]), np.empty(0), q, np.array([1., 2.]),
        (probabilities,), None, None, None, -12., -10.,
        np.array([ORIGIN, END]), np.array([[.5, .5], [.3, .7]]), ORIGIN, 1., optimizer,
    )
    result = summary(temporal, marks={"score": MarkDistribution(("1", "2"), probabilities)}, modulate_baseline=True)
    table = result.sections["Latent State Parameters"]
    np.testing.assert_allclose(table["stationary_probability"], [2/3, 1/3])
    np.testing.assert_allclose(table["expected_holding_hours"], [10., 5.])
    np.testing.assert_allclose(table["terminal_filtered_probability"], [.3, .7])
    np.testing.assert_allclose(result.sections["Mark Distribution: score"]["probability"], probabilities.ravel())
    assert result.filtered_states.dims == ("time", "state")
    assert result.sections["Optimization Diagnostics"]["converged"]


def test_summary_and_forecast_plots():
    pytest.importorskip("plotly")
    temporal = DeterministicFit(np.array([.8, .8]), np.empty(0), -12., ORIGIN, 1., None)
    result = summary(temporal)
    figures = result.plot(show=False)
    assert len(figures["Baseline Parameters"].data) == 2

    with pytest.raises(ValueError, match="Unknown plots"):
        result.plot("invalid", show=False)

    fitted = ProcessFit(("a", "b"), END, 12, 12, temporal, {}, None, 0.)
    forecast = predict_process(fitted, END, END + np.timedelta64(2, "h"), n_simulations=10, seed=7)
    figures = forecast.plot(show=False)
    assert set(figures) == {"pmf", "hourly_pmf", "cdf", "arrival_intensity", "intensity"}
    assert len(figures["intensity"].data) == 2
    assert len(figures["cdf"].data) == 2
    hourly = figures["hourly_pmf"]
    assert hourly.data[0].type == "bar"
    assert len(hourly.frames) == forecast.hourly_pmf.sizes["hour"]

    for i, frame in enumerate(hourly.frames):
        np.testing.assert_array_equal(frame.data[0].x, forecast.hourly_pmf["count"])
        np.testing.assert_allclose(frame.data[0].y, forecast.hourly_pmf.isel(hour=i))

    assert figures["pmf"].layout.xaxis.dtick == hourly.layout.xaxis.dtick == 1
    assert figures["pmf"].layout.title.text == "Probability Mass Function"
    assert hourly.layout.title.text == "Hourly Probability Mass Function"
    assert figures["cdf"].layout.title.text == "Cumulative Distribution and Survival Functions"
    assert figures["cdf"].data[0].line.color == "#B84886"
    assert figures["cdf"].data[1].line.color == "#81c8f8"
    assert figures["intensity"].data[0].line.shape == "hv"
    assert figures["pmf"].layout.paper_bgcolor == "#1a1a1a"


@pytest.mark.parametrize("counts", ([0], [0, 1, 2], [0, 3, 6]))
@pytest.mark.parametrize("n_hours", (1, 2))
def test_count_plot_support(counts, n_hours):
    pytest.importorskip("plotly")
    import xarray as xr
    from stochasticity_engine.analysis.plots import _hourly_pmf, _pmf

    probabilities = np.full((n_hours, len(counts)), 1 / len(counts))
    hourly = xr.DataArray(
        probabilities, dims=("hour", "count"),
        coords={
            "hour": END + np.arange(n_hours).astype("timedelta64[h]"),
            "count": counts,
        },
    )
    pmf = _pmf(hourly.isel(hour=0), "Probability Mass Function")
    animated = _hourly_pmf(hourly)

    for figure in (pmf, animated):
        assert figure.data[0].type == "bar"
        assert figure.layout.xaxis.dtick == 1
        assert tuple(figure.layout.xaxis.range) == (-.5, counts[-1] + .5)
        np.testing.assert_array_equal(figure.data[0].x, counts)
        np.testing.assert_allclose(figure.data[0].y, probabilities[0])

    assert len(animated.frames) == (n_hours if n_hours > 1 else 0)

    for i, frame in enumerate(animated.frames):
        np.testing.assert_allclose(frame.data[0].y, probabilities[i])
        assert frame.data[0].marker.color == "#818cf8"


def test_public_summary():
    pl = pytest.importorskip("polars")
    occurrences = pl.DataFrame({
        "time": ORIGIN + np.array([1, 2, 2, 3], dtype="timedelta64[h]"),
        "score": [1, 1, 2, 2],
    })
    exposure = pl.DataFrame({
        "start": np.array([ORIGIN]), "end": np.array([END]),
    })
    model = TemporalPointProcess(occurrences, exposure, timestamp="time", marks="score")

    with pytest.raises(RuntimeError, match="fit"):
        model.summary()

    result = model.fit().summary()
    assert result.tables["Baseline Parameters"]["occurrences"].item() == 4
    assert "Model Statistics" in repr(result)
    assert "Model Statistics" in result._repr_html_()


def test_composed_summary_plots():
    pytest.importorskip("plotly")
    params = np.r_[np.zeros(31), .2, -.3]
    q = np.array([[-.1, .1], [.2, -.2]])
    alpha = np.array([[.1, .2], [.3, .1]])
    probabilities = np.array([[[.2, .8], [.3, .7]], [[.6, .4], [.1, .9]]])
    temporal = LatentFit(
        np.array([.4, .8]), params, q, np.array([1., 2.]),
        (probabilities,), alpha, 1., np.zeros(2), -12., -10.,
        np.array([ORIGIN, END]), np.array([[.5, .5], [.3, .7]]),
        ORIGIN, 10., None,
    )
    batch = BatchFit(np.array([1, 2]), np.array([[0., 1.], [1., 0.]]), 0.)
    marks = {"score": MarkDistribution(("1", "2"), probabilities)}
    result = summary(
        temporal, batch=batch, marks=marks, calendar=True, trend=True,
        changepoints=(ORIGIN + np.timedelta64(5, "h"),), modulate_baseline=True,
    )
    figures = result.plot(show=False)
    np.testing.assert_allclose(figures["Excitation Parameters"].data[0].z, alpha * [2., 1.])
    np.testing.assert_allclose(figures["Transition Rates"].data[0].z, q)
    np.testing.assert_allclose(figures["Mark Distribution: score"].data[0].z, probabilities.reshape(4, 2))
    assert len(figures["Filtered States"].data) == 2
    assert "Batch Distribution" in figures
    np.testing.assert_allclose(figures["Latent Baseline Rates"].data[0].z, [[.4, .8], [.8, 1.6]])

    fitted = ProcessFit(("a", "b"), END, 12, 8, temporal, marks, batch, 0.)
    forecast = predict_process(
        fitted, END, END + np.timedelta64(2, "h"), calendar=True, trend=True,
        n_simulations=20, seed=7,
    )
    figure = forecast.plot("mark_distribution:score", show=False)["mark_distribution:score"]
    np.testing.assert_allclose(figure.data[0].z, forecast.mark_distribution["score"].values)
    assert figure.data[0].colorscale[0] == (0., "#000000")
    assert figure.data[0].colorscale[-1] == (1., "#ff963e")


def test_calendar_tables_preserve_numeric_precision():
    import polars as pl

    coefficients = np.arange(31) / 13
    temporal = DeterministicFit(
        np.array([.8, .8]), coefficients, -12., ORIGIN, 1., None,
    )
    result = summary(temporal, calendar=True)
    tables = result.tables
    weekday = tables["Weekday Effects"]
    hourly = tables["Hourly Effects"]

    assert weekday.shape == (2, 8)
    assert hourly.shape == (2, 25)
    assert weekday["parameter"].to_list() == ["coefficient", "multiplier"]
    assert hourly["parameter"].to_list() == ["coefficient", "multiplier"]
    assert weekday.schema["Tue"] == pl.Float64
    assert hourly.schema["00:00"] == pl.Float64
    assert weekday["Tue"][0] == coefficients[1]
    assert hourly["23:00"][1] == np.exp(coefficients[-1])
    for name in ("Model Statistics", "Optimization Diagnostics"):
        table = tables[name]
        assert table.columns == ["statistic", "value"]
        assert table.schema["value"] == pl.Object
        assert dict(table.iter_rows()) == result.sections[name]



@pytest.mark.parametrize("cross", (False, True))
def test_excitation_table_layout(cross):
    alpha = (
        np.array([[.1, .2], [.3, .1]])
        if cross
        else np.array([.1, .2])
    )
    temporal = HawkesFit(
        np.array([.4, .8]), np.empty(0), alpha, 1.,
        -10., np.zeros(2), ORIGIN, 1., None,
    )
    batch = BatchFit(np.array([1, 2]), np.array([[0., 1.], [1., 0.]]), 0.)
    table = summary(temporal, batch=batch).tables["Excitation Parameters"]
    expected = alpha * [2., 1.]
    effective = table.filter(table["parameter"] == "offspring_arrivals_per_arrival")

    if cross:
        assert table.columns == ["parameter", "target", "source: a", "source: b"]
        assert effective["target"].to_list() == ["a", "b"]
        np.testing.assert_allclose(effective.select("source: a", "source: b").to_numpy(), expected)

    else:
        assert table.columns == ["parameter", "source: a", "source: b"]
        np.testing.assert_allclose(effective.select("source: a", "source: b").to_numpy()[0], expected)


def test_grouped_latent_mark_and_batch_tables():
    import polars as pl

    q = np.array([[-.1, .1], [.2, -.2]])
    probabilities = np.array([
        [[.2, .8], [.3, .7]],
        [[.6, .4], [.1, .9]],
    ])
    temporal = LatentFit(
        np.array([.4, .8]), np.empty(0), q, np.array([1., 2.]),
        (probabilities,), None, None, None, -12., -10.,
        np.array([ORIGIN, END]), np.array([[.5, .5], [.3, .7]]),
        ORIGIN, 1., None,
    )
    batch = BatchFit(np.array([1, 2]), np.array([[0., 1.], [1., 0.]]), 0.)
    result = summary(
        temporal, batch=batch, modulate_baseline=True,
        marks={"score": MarkDistribution(("1", "2"), probabilities)},
    )
    tables = result.tables
    marks = tables["Mark Distribution: score"]
    assert marks.columns == ["state", "dimension", "estimated", "category: 1", "category: 2"]
    assert marks["state"].to_list() == [0, 0, 1, 1]
    assert marks["dimension"].to_list() == ["a", "b", "a", "b"]
    assert marks.schema["category: 1"] == pl.Float64
    np.testing.assert_allclose(
        marks.select("category: 1", "category: 2").to_numpy(), probabilities.reshape(4, 2),
    )
    rates = tables["Latent Baseline Rates"]
    assert rates.columns == ["state", "dimension: a", "dimension: b"]
    np.testing.assert_allclose(
        rates.select("dimension: a", "dimension: b").to_numpy(), [[.4, .8], [.8, 1.6]],
    )
    batches = tables["Batch Distribution"]
    assert batches.columns == ["dimension", "estimated", "batch_size: 1", "batch_size: 2"]
    np.testing.assert_allclose(
        batches.select("batch_size: 1", "batch_size: 2").to_numpy(), batch.probabilities,
    )


def test_unestimated_distribution_table():
    temporal = DeterministicFit(
        np.array([.8, 0.]), np.empty(0), -12., ORIGIN, 1., None,
    )
    probabilities = np.array([[.3, .7], [0., 0.]])
    result = summary(
        temporal, marks={"score": MarkDistribution(("state", "estimated"), probabilities)},
    )
    table = result.tables["Mark Distribution: score"]
    assert table.columns == ["dimension", "estimated", "category: state", "category: estimated"]
    assert table["estimated"].to_list() == [True, False]
    np.testing.assert_allclose(
        table.select("category: state", "category: estimated").to_numpy(), probabilities,
    )


@pytest.mark.parametrize("modulate_marks", (False, True))
def test_univariate_summary_tables(modulate_marks):
    q = np.array([[-.1, .1], [.2, -.2]])
    probabilities = (
        np.array([[[.2, .8]], [[.6, .4]]])
        if modulate_marks
        else np.array([[.2, .8]])
    )
    temporal = LatentFit(
        np.array([.4]), np.empty(0), q, np.array([1., 2.]),
        (probabilities,), np.array([.1]), 1., np.zeros(1), -12., -10.,
        np.array([ORIGIN, END]), np.array([[.5, .5], [.3, .7]]),
        ORIGIN, 1., None,
    )
    batch = BatchFit(np.array([1, 2]), np.array([[.5, .5]]), 0.)
    fitted = ProcessFit(
        (None,), END, 6, 4, temporal,
        {"score": MarkDistribution(("1", "2"), probabilities)}, batch, 0.,
    )
    result = build_summary(
        fitted, observation_start=ORIGIN,
        event_counts=np.array([6]), arrival_counts=np.array([4]),
        exposure_hours=np.array([10.]), modulate_baseline=True,
    )
    tables = result.tables
    assert "dimension" not in tables["Baseline Parameters"].columns
    assert tables["Excitation Parameters"].columns == ["parameter", "value"]
    np.testing.assert_allclose(tables["Excitation Parameters"]["value"].to_numpy(), [.1, .1, .15])
    assert tables["Latent Baseline Rates"].columns == ["state", "baseline_arrival_rate"]
    np.testing.assert_allclose(tables["Latent Baseline Rates"]["baseline_arrival_rate"].to_numpy(), [.4, .8])
    marks = tables["Mark Distribution: score"]
    assert marks.columns == [
        *(["state"] if modulate_marks else []),
        "estimated", "category: 1", "category: 2",
    ]
    np.testing.assert_allclose(
        marks.select("category: 1", "category: 2").to_numpy(), probabilities.reshape(-1, 2),
    )
    assert tables["Batch Distribution"].columns == ["estimated", "batch_size: 1", "batch_size: 2"]
    assert result.sections["Baseline Parameters"]["dimension"] == [None]


@pytest.mark.parametrize("modulate_marks", (False, True))
def test_univariate_plot_labels(modulate_marks):
    pytest.importorskip("plotly")
    q = np.array([[-.1, .1], [.2, -.2]])
    probabilities = (
        np.array([[[.2, .8]], [[.6, .4]]])
        if modulate_marks
        else np.array([[.2, .8]])
    )
    temporal = LatentFit(
        np.array([.4]), np.empty(0), q, np.array([1., 2.]),
        (probabilities,), np.array([.1]), 1., np.zeros(1), -12., -10.,
        np.array([ORIGIN, END]), np.array([[.5, .5], [.3, .7]]),
        ORIGIN, 1., None,
    )
    batch = BatchFit(np.array([1, 2]), np.array([[.5, .5]]), 0.)
    fitted = ProcessFit(
        (None,), END, 6, 4, temporal,
        {"score": MarkDistribution(("1", "2"), probabilities)}, batch, 0.,
    )
    result = build_summary(
        fitted, observation_start=ORIGIN,
        event_counts=np.array([6]), arrival_counts=np.array([4]),
        exposure_hours=np.array([10.]), modulate_baseline=True,
    )
    figures = result.plot(show=False)
    assert not figures["Baseline Parameters"].layout.xaxis.showticklabels
    assert figures["Excitation Parameters"].data[0].type == "bar"
    assert figures["Latent Baseline Rates"].data[0].type == "bar"
    assert figures["Batch Distribution"].data[0].type == "bar"
    marks = figures["Mark Distribution: score"].data[0]

    if modulate_marks:
        assert marks.type == "heatmap"
        assert list(marks.y) == ["State 0", "State 1"]

    else:
        assert marks.type == "bar"

    assert all("All dimensions" not in figure.to_json() for figure in figures.values())
    forecast = predict_process(
        fitted, END, END + np.timedelta64(2, "h"), n_simulations=20, seed=7,
    )
    figures = forecast.plot(show=False)
    assert not figures["intensity"].data[0].showlegend
    assert not figures["arrival_intensity"].data[0].showlegend
    assert figures["mark_distribution:score"].data[0].type == "bar"
    assert all("All dimensions" not in figure.to_json() for figure in figures.values())
