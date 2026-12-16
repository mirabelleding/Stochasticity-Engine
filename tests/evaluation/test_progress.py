from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from time import perf_counter

import pytest
from stochasticity_engine.evaluation import progress


class Results:
    def __init__(self, rows):
        self.rows = rows

    def iter_rows(self, *, named):
        assert named

        return iter(self.rows)


def history():
    return Results([
        {
            "trial": 2,
            "bic": 10.,
            "status": "completed",
            "fit_seconds": 1.,
            "trial_seconds": 2.,
        },
        {
            "trial": 1,
            "bic": 20.,
            "status": "completed",
            "fit_seconds": 2.,
            "trial_seconds": 3.,
        },
        {"trial": 3, "bic": None, "status": "timeout", "trial_seconds": 4.},
    ])


def renderer(**kwargs):
    return progress.OptimizationProgress(
        enabled=kwargs.pop("enabled", True),
        method="bayesian",
        objective="bic",
        direction=-1,
        total=4,
        timeout=120.,
        **kwargs,
    )


def test_html_dashboard():
    @dataclass
    class Trend:
        label: str = "<script>"

    html = progress.render_dashboard(
        history(),
        method="bayesian",
        objective="bic",
        direction=-1,
        total=4,
        status="Running",
        elapsed=12.,
        trial=4,
        config={"trend": Trend()},
        trial_elapsed=3.,
        timeout=120.,
    )
    assert type(html) is str
    assert html
    assert "&lt;script&gt;" in html and "<script>" not in html


@pytest.mark.parametrize("elapsed, clock", (
    (0., "2m 00s"),
    (60., "1m 00s"),
    (125., "0.0s"),
))
def test_timeout_countdown(elapsed, clock):
    html = progress.render_dashboard(
        None,
        method="grid",
        objective="bic",
        direction=-1,
        total=1,
        trial=1,
        status="Running",
        trial_elapsed=elapsed,
        timeout=120.,
    )

    assert f"trial timeout: {clock} remaining" in html


def test_no_timeout_displays_elapsed():
    html = progress.render_dashboard(
        None,
        method="grid",
        objective="bic",
        direction=-1,
        total=1,
        trial=1,
        status="Running",
        trial_elapsed=3.,
    )
    assert "3.0s elapsed" in html
    assert "trial timeout:" not in html


def test_trial_configurations_in_static_dashboard():
    @dataclass
    class Trend:
        label: str

    records = history()
    records.rows[0]["candidate_index"] = 0
    records.rows[1]["candidate_index"] = 2
    records.rows[2]["candidate_index"] = 1
    candidates = [
        {"trend": Trend("<first>")},
        {"trend": Trend("<second>")},
        {"trend": None},
    ]
    html = progress.render_dashboard(
        records,
        method="bayesian",
        objective="bic",
        direction=-1,
        total=4,
        candidates=candidates,
    )
    assert html.count('<details data-trial=') == 3
    assert "<first>" not in html and "&lt;first&gt;" in html
    assert "<second>" not in html and "&lt;second&gt;" in html
    assert html.index('data-trial="1"') < html.index('data-trial="2"')
    assert html.index('data-trial="2"') < html.index('data-trial="3"')

    second = html.split('data-trial="2"', 1)[1].split('</details>', 1)[0]
    third = html.split('data-trial="3"', 1)[1].split('</details>', 1)[0]

    assert "&lt;first&gt;" in second
    assert "&lt;second&gt;" in third
    assert 'class="se-chevron"' in second
    assert 'class="se-best"' in html
    assert html.count(
        '<span class="se-best-label">Best</span>'
    ) == 1
    assert '<span class="se-best-label">Best</span>' in second
    assert '<span class="se-status-label">Completed</span>' not in second
    assert '<span class="se-status-label">Timeout</span>' in third
    assert '<span class="se-best-label">Best</span>' not in third


def test_notebook_reuses_display(monkeypatch):
    displayed = []
    monkeypatch.setattr(progress, "_notebook_display", lambda: displayed.append)
    records = history()
    view = renderer()

    with view.trial(4, {}, records, perf_counter()):
        dashboard = view._dashboard
        previous = dashboard._history.children
        view._publish(records, heartbeat=True)
        assert dashboard._history.children == previous

    view.finish(records, "Interrupted")

    assert len(displayed) == 1
    assert displayed[0] is dashboard.widget
    assert dashboard._history.children == previous
    assert "Interrupted" in dashboard._overview.value


def test_notebook_reveals_trials_without_changing_widget_children():
    @dataclass
    class Trend:
        label: str

    candidates = [{"trend": Trend("A")}, {"trend": Trend("B")}]
    dashboard = progress._NotebookDashboard("bic", candidates, total=4)
    children = dashboard._history.children
    changes = []
    dashboard._history.observe(changes.append, names="children")

    assert len(children) == 5
    assert dashboard._header.layout.display == "none"
    assert dashboard._history.layout.display == "none"
    assert all(slot.layout.display == "none" for slot in children[1:])
    assert all(slot.value == "" for slot in children[1:])

    records = history()
    first, second = sorted(records.rows[:2], key=lambda row: row["trial"])
    first["candidate_index"], second["candidate_index"] = 1, 0
    dashboard.update("first", [first], first)
    previous = dashboard._rows[1]

    assert dashboard._history.children == children
    assert previous is children[1]
    assert previous.layout.display == ""
    assert children[2].layout.display == "none"
    assert dashboard._header.layout.display == ""
    assert dashboard._history.layout.display == ""

    html = previous.value

    assert "label=B" in html
    assert "se-best" in previous._dom_classes

    dashboard.update("second", [first, second], second)

    assert dashboard._rows[1] is previous
    assert dashboard._history.children == children
    assert dashboard._rows[2] is children[2]
    assert children[2].layout.display == ""
    assert children[3].layout.display == "none"
    assert previous.value == html
    assert "se-best" not in previous._dom_classes
    assert "se-best" in dashboard._rows[2]._dom_classes
    assert "label=A" in dashboard._rows[2].value
    assert dashboard._overview.value == "second"

    third = records.rows[2]
    third["candidate_index"] = 0
    dashboard.update("third", [first, second, third], second)

    assert dashboard._history.children == children
    assert children[3].layout.display == ""
    assert "Timeout" in children[3].value
    assert children[4].layout.display == "none"
    assert previous.value == html
    assert not changes


def test_notebook_keeps_active_panel_between_trials(monkeypatch):
    displayed = []
    monkeypatch.setattr(progress, "_notebook_display", lambda: displayed.append)
    now = [100.]
    monkeypatch.setattr(progress, "perf_counter", lambda: now[0])
    view = renderer()
    config = {"trend": "LinearTrend"}
    first = history().rows[1]

    with view.trial(1, config, None, now[0]):
        dashboard = view._dashboard
        configuration = dashboard._active_configuration.value
        config_changes, layout_changes = [], []
        dashboard._active_configuration.observe(
            config_changes.append, names="value",
        )
        dashboard._active.layout.observe(
            layout_changes.append, names="display",
        )
        now[0] += 2.
        view._publish(None, heartbeat=True)

        assert "1m 58s remaining" in dashboard._active_overview.value
        assert dashboard._active_configuration.value == configuration

    view.completed(Results([first]), first)

    assert dashboard._active.layout.display == ""
    assert "Trial 1/4 · Completed" in dashboard._active_overview.value
    assert "3.0s elapsed" in dashboard._active_overview.value
    assert dashboard._active_configuration.value == configuration
    assert not config_changes
    assert not layout_changes
    assert dashboard._rows[1].layout.display == ""

    with view.trial(2, {"trend": "Other"}, Results([first]), now[0]):
        assert dashboard._active.layout.display == ""
        assert "Trial 2/4 · Fitting" in dashboard._active_overview.value
        assert "Other" in dashboard._active_configuration.value
        assert len(config_changes) == 1
        assert not layout_changes

    assert len(displayed) == 1

    view.finish(Results([first]), "Interrupted")
    assert "Interrupted" in dashboard._overview.value


def test_dashboard_escapes_overview_fields():
    html = progress.render_dashboard(
        None,
        method="<img>",
        objective="<script>",
        direction=-1,
        total=1,
        status="<strong>",
    )
    assert "&lt;Img&gt;" in html
    assert "&lt;Script&gt;" in html
    assert "&lt;strong&gt;" in html
    assert "<Img>" not in html
    assert "<Script>" not in html


def test_redirected_output_no_heartbeat(monkeypatch, capsys):
    monkeypatch.setattr(progress, "_notebook_display", lambda: None)
    view = renderer()

    with view.trial(4, {}, history(), perf_counter()):
        view._publish(history(), heartbeat=True)
        view._publish(history(), heartbeat=True)

    view.finish(history(), "Interrupted")
    lines = capsys.readouterr().err.splitlines()

    assert len(lines) == 2
    assert lines[-1] == "[4/4] Interrupted"


def test_terminal_updates_in_place(monkeypatch):
    class Terminal(StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    monkeypatch.setattr(progress, "_notebook_display", lambda: None)
    monkeypatch.setattr(progress.sys, "stderr", stream)

    view = renderer()
    with view.trial(4, {}, history(), perf_counter()):
        view._publish(history(), heartbeat=True)

    view.finish(history(), "Interrupted")

    assert stream.getvalue().count("\n") == 1
    assert stream.getvalue().count("\r") == 3


def test_silent_does_not_detect_notebook(monkeypatch, capsys):
    def fail():
        pytest.fail("Notebook detection should not run in silent mode.")

    monkeypatch.setattr(progress, "_notebook_display", fail)

    view = renderer(enabled=False)
    with view.trial(1, {}, None, perf_counter()):
        pass

    view.finish(None, "Finished")
    assert capsys.readouterr().err == ""
