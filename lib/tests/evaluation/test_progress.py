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


def test_notebook_reuses_display(monkeypatch):
    class Handle:
        def __init__(self):
            self.updates = []

        def update(self, html):
            self.updates.append(html)

    handle = Handle()
    displayed = []

    def display(html, *, display_id):
        assert display_id
        displayed.append(html)

        return handle

    monkeypatch.setattr(progress, "_notebook_display", lambda: (str, display))
    view = renderer()
    with view.trial(4, {}, history(), perf_counter()):
        view._publish(history(), heartbeat=True)

    view.finish(history(), "Interrupted")
    assert len(displayed) == 1
    assert len(handle.updates) == 2
    assert "Interrupted" in handle.updates[-1]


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
