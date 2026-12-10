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
        {"trial": 2, "bic": 10., "status": "completed", "fit_seconds": 1., "trial_seconds": 2.},
        {"trial": 1, "bic": 20., "status": "completed", "fit_seconds": 2., "trial_seconds": 3.},
        {"trial": 3, "bic": None, "status": "timeout", "trial_seconds": 4.},
    ])


def renderer(**kwargs):
    return progress.OptimizationProgress(
        enabled=kwargs.pop("enabled", True), method="bayesian", objective="bic",
        direction=-1, total=4, timeout=120., **kwargs,
    )


def test_html_dashboard():
    @dataclass
    class Trend:
        label: str = "<script>"

    html = progress.render_dashboard(
        history(), method="bayesian", objective="bic", direction=-1,
        total=4, status="Running", elapsed=12., trial=4, config={"trend": Trend()},
        trial_elapsed=3., timeout=120.,
    )
    assert "3/4 trials finished" in html
    assert "10.0000" in html
    assert "Best" in html and "Timeout" in html
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "Trial 4/4" in html and "2.50%" in html
    assert "3.0s elapsed" not in html
    assert "trial timeout: 1m 57s remaining" in html
    assert html.count('height:7px;background:') == 2
    assert html.index("20.0000", html.index("Trial history")) < html.index("10.0000", html.index("Trial history"))


@pytest.mark.parametrize("elapsed, clock, width, color", (
    (0., "2m 00s", "0.00%", "#239b70"),
    (2., "1m 58s", "1.67%", "#239b70"),
    (60., "1m 00s", "50.00%", "#c48725"),
    (72., "48.0s", "60.00%", "#c48725"),
    (102., "18.0s", "85.00%", "#d65b60"),
    (108., "12.0s", "90.00%", "#d65b60"),
    (120., "0.0s", "100.00%", "#d65b60"),
    (125., "0.0s", "100.00%", "#d65b60"),
))
def test_timeout_countdown(elapsed, clock, width, color):
    html = progress.render_dashboard(
        None, method="grid", objective="bic", direction=-1,
        total=1, trial=1, status="Running", trial_elapsed=elapsed, timeout=120.,
    )
    assert f"trial timeout: {clock} remaining" in html
    assert "font-style:italic" in html
    assert f"width:{width};height:100%;background:{color}" in html
    assert html.index("trial timeout:") < html.index('height:7px;background:', html.index("Trial 1/1"))
    assert "s elapsed</span>" not in html
    assert html.count('height:7px;background:') == 2


def test_no_timeout_displays_elapsed():
    html = progress.render_dashboard(
        None, method="grid", objective="bic", direction=-1,
        total=1, trial=1, status="Running", trial_elapsed=3.,
    )
    assert "3.0s elapsed" in html
    assert "trial timeout:" not in html
    assert html.count('height:7px;background:') == 1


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
    assert "Trial 4/4" in handle.updates[-1]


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
