"""Notebook and terminal presentation of optimizer trial progress."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from importlib.resources import files
from math import isfinite
from shutil import get_terminal_size
from threading import Event, Thread
from time import perf_counter
from typing import Any, TypeAlias

import polars as pl
from ipywidgets import HTML, Layout, VBox
from jinja2 import Environment, PackageLoader, StrictUndefined

from stochasticity_engine.core._types import TrialRow

NotebookDisplay: TypeAlias = Callable[..., Any]
Candidates: TypeAlias = Sequence[Mapping[str, object]]

_DASHBOARD = Environment(
    loader=PackageLoader(__package__, ""),
    autoescape=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
).get_template("dashboard.html.j2").module

_STYLESHEET = (
    files(__package__)
    .joinpath("dashboard.css")
    .read_text(encoding="utf-8")
)


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"

    if seconds < 60:
        return f"{seconds:.1f}s"

    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)

    return (
        f"{hours}h {minutes:02}m {seconds:02}s"
        if hours
        else f"{minutes}m {seconds:02}s"
    )


def _score(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _history(
    results: pl.DataFrame | None,
    objective: str,
    direction: int,
) -> tuple[list[TrialRow], TrialRow | None]:
    rows = (
        [] if results is None
        else list(results.iter_rows(named=True))
    )
    rows.sort(key=lambda row: row["trial"])
    valid = [
        row for row in rows
        if row["status"] == "completed"
        and row.get(objective) is not None
        and isfinite(row[objective])
    ]
    best = max(
        valid,
        key=lambda row: direction * row[objective],
        default=None,
    )

    return rows, best


def _format_value(value: object) -> str:
    if value is None:
        return "—"

    if isinstance(value, (list, tuple, range)):
        return ", ".join(map(str, value))

    return str(value)


def _configuration(
    config: Mapping[str, object] | None,
) -> list[tuple[str, str]]:
    if config is None:
        return []

    entries = []

    for name, value in config.items():
        label = name.replace("_", " ").title()

        if value is not None and is_dataclass(value):
            details = "; ".join(
                f"{field.name.replace('_', ' ')}="
                f"{_format_value(getattr(value, field.name))}"
                for field in fields(value)
            )
            description = f"{type(value).__name__}: {details}"

        else:
            description = _format_value(value)

        entries.append((label, description))

    return entries


def _overview_data(
    rows: Sequence[TrialRow],
    best: TrialRow | None,
    *,
    method: str,
    objective: str,
    direction: int,
    total: int,
    elapsed: float | None = None,
    status: str = "Ready",
    trial_elapsed: float | None = None,
) -> dict[str, Any]:
    completed = len(rows)
    trial_time = sum(
        row.get("trial_seconds")
        or 0. for row in rows
    )
    average = trial_time / completed if completed else None
    remaining = (
        None
        if average is None or status != "Running"
        else max(
            0.,
            (total - completed) * average
            - (trial_elapsed or 0.)
        )
    )
    objective_label = objective.replace("_", " ").title()
    best_score = _score(
        None if best is None
        else best[objective]
    )

    return {
        "method": method.title(),
        "objective": objective_label,
        "direction": "Maximize" if direction > 0 else "Minimize",
        "completed": completed,
        "total": total,
        "status": status,
        "percentage": (
            100 * min(1., max(0., completed / max(1, total)))
        ),
        "metrics": (
            (f"Best {objective_label}", best_score),
            (
                "Elapsed" if elapsed is not None else "Total trial time",
                _duration(elapsed if elapsed is not None else trial_time),
            ),
            ("Avg. trial", _duration(average)),
            ("Est. remaining", _duration(remaining)),
        ),
    }


def _active_data(
    trial: int | None,
    total: int,
    *,
    config: Mapping[str, object] | None = None,
    status: str = "Running",
    trial_elapsed: float | None = None,
    timeout: float | None = None,
) -> dict[str, Any] | None:
    if trial is None:
        return None

    running = status == "Running"
    label = "Fitting / evaluating" if running else status
    clock = f"{_duration(trial_elapsed)} elapsed"
    percentage, color = None, None

    if timeout is not None:
        fraction = min(1., max(0., (trial_elapsed or 0.) / timeout))
        percentage = 100 * fraction
        color = (
            "#239b70"
            if fraction < .5
            else "#c48725"
            if fraction < .85
            else "#d65b60"
        )

        if running:
            remaining = _duration(
                max(0., timeout - (trial_elapsed or 0.))
            )
            clock = f"trial timeout: {remaining} remaining"

    return {
        "number": trial,
        "total": total,
        "label": label,
        "clock": clock,
        "percentage": percentage,
        "color": color,
        "countdown": running and timeout is not None,
        "configuration": _configuration(config),
    }


def _history_headings(objective: str) -> tuple[str, ...]:
    return (
        "Trial", objective.replace("_", " ").title(),
        "Fit time", "Duration", "Status",
    )


def _trial_data(
    row: TrialRow,
    objective: str,
    candidates: Candidates | None,
    *,
    striped: bool,
    best: bool = False,
) -> dict[str, Any]:
    state = row["status"]
    colors = {
        "completed": "#239b70",
        "timeout": "#c48725",
        "failed": "#d65b60",
    }
    index = row.get("candidate_index")
    config = (
        candidates[index]
        if (
            candidates is not None
            and isinstance(index, int)
            and 0 <= index < len(candidates)
        )
        else None
    )

    return {
        "number": row["trial"],
        "values": (
            row["trial"],
            _score(row.get(objective)),
            _duration(row.get("fit_seconds")),
            _duration(row.get("trial_seconds")),
        ),
        "status": state.title(),
        "color": colors.get(state, "inherit"),
        "striped": striped,
        "best": best,
        "expandable": config is not None,
        "configuration": _configuration(config),
    }


def render_dashboard(
    results: pl.DataFrame | None,
    *,
    method: str,
    objective: str,
    direction: int,
    total: int,
    elapsed: float | None = None,
    status: str = "Ready",
    trial: int | None = None,
    config: Mapping[str, object] | None = None,
    trial_elapsed: float | None = None,
    timeout: float | None = None,
    candidates: Candidates | None = None,
) -> str:
    """Render a standalone dashboard with expandable trial configurations."""
    rows, best = _history(results, objective, direction)
    overview = _overview_data(
        rows, best,
        method=method,
        objective=objective,
        direction=direction,
        total=total,
        elapsed=elapsed,
        status=status,
        trial_elapsed=trial_elapsed,
    )
    active = _active_data(
        trial, total,
        config=config,
        status=status,
        trial_elapsed=trial_elapsed,
        timeout=timeout,
    )
    entries = [
        _trial_data(
            row, objective, candidates,
            striped=bool(i % 2),
            best=best is not None and row["trial"] == best["trial"],
        )
        for i, row in enumerate(rows)
    ]

    return str(_DASHBOARD.dashboard(
        overview, active, _history_headings(objective), entries, _STYLESHEET,
    ))


class _NotebookDashboard:
    """Maintain independent widget views for immutable completed trials."""

    def __init__(
        self,
        objective: str,
        candidates: Candidates | None,
        *,
        total: int,
    ) -> None:
        self._objective = objective
        self._candidates = candidates
        self._overview = HTML(layout=Layout(width="100%", margin="0"))
        self._active_overview = HTML(
            layout=Layout(width="100%", margin="0"),
        )
        self._active_configuration = HTML(
            layout=Layout(width="100%", margin="0"),
        )
        self._active = VBox(
            (self._active_overview, self._active_configuration),
            layout=Layout(width="100%", display="none"),
        )
        self._active.add_class("se-active-section")
        self._header = HTML(
            value=_DASHBOARD.history_heading(),
            layout=Layout(width="100%", margin="0", display="none"),
        )
        columns = HTML(
            value=_DASHBOARD.history_columns(
                _history_headings(objective)
            ),
            layout=Layout(width="100%", margin="0", flex="0 0 auto"),
        )
        # Mount every trial slot once to avoid rebuilding the widget view.
        self._slots = tuple(
            HTML(
                layout=Layout(
                    width="100%",
                    margin="0",
                    flex="0 0 auto",
                    display="none",
                ),
            )
            for _ in range(total)
        )
        self._history = VBox(
            (columns, *self._slots),
            layout=Layout(
                width="100%",
                max_height="340px",
                overflow="auto",
                margin="6px 0 0",
                display="none",
            ),
        )
        self._history.add_class("se-history-scroll")
        self._rows: dict[int, HTML] = {}
        self._best: int | None = None
        # Keep styles in an independent, always-mounted widget.
        self._style = HTML(
            value=_DASHBOARD.stylesheet(_STYLESHEET),
            layout=Layout(height="0", min_height="0", margin="0"),
        )
        self.widget = VBox(
            (
                self._style, self._overview, self._active,
                self._header, self._history,
            ),
            layout=Layout(width="100%", max_width="950px", margin="0"),
        )
        self.widget.add_class("se-dashboard")

    def update(
        self,
        overview: str,
        rows: Sequence[TrialRow],
        best: TrialRow | None,
        *,
        active: Mapping[str, Any] | None = None,
    ) -> None:
        if self._overview.value != overview:
            self._overview.value = overview

        if active is None:
            if self._active.layout.display != "none":
                self._active.layout.display = "none"

        else:
            timer = _DASHBOARD.active_overview(active)
            configuration = _DASHBOARD.configuration(active["configuration"])

            if self._active_overview.value != timer:
                self._active_overview.value = timer

            if self._active_configuration.value != configuration:
                self._active_configuration.value = configuration

            if self._active.layout.display == "none":
                self._active.layout.display = ""

        added = []

        for row in rows:
            number = row["trial"]

            if number not in self._rows:
                widget = self._slots[number - 1]
                widget.value = _DASHBOARD.trial(
                    _trial_data(
                        row, self._objective, self._candidates,
                        striped=bool((number - 1) % 2),
                    ),
                    dynamic_best=True,
                )
                self._rows[number] = widget
                added.append(widget)

        winner = None if best is None else best["trial"]

        if winner != self._best:
            if self._best is not None:
                self._rows[self._best].remove_class("se-best")

            if winner is not None:
                self._rows[winner].add_class("se-best")

            self._best = winner

        # Populate and highlight hidden rows before revealing them.
        for widget in added:
            widget.layout.display = ""

        if rows and self._history.layout.display == "none":
            self._header.layout.display = ""
            self._history.layout.display = ""


def _notebook_display() -> NotebookDisplay | None:
    try:
        from IPython import get_ipython
        from IPython.display import display

    except ImportError:
        return None

    shell = get_ipython()

    return display if getattr(shell, "kernel", None) is not None else None


class OptimizationProgress:
    """One persistent display; the optimizer remains the owner of all results."""

    def __init__(
        self,
        *,
        enabled: bool,
        method: str,
        objective: str,
        direction: int,
        total: int,
        timeout: float | None,
        candidates: Candidates | None = None,
    ) -> None:
        self.enabled = enabled
        self.method, self.objective, self.direction = method, objective, direction
        self.total, self.timeout = total, timeout
        self._candidates = candidates
        self.started = perf_counter()
        self._stream = sys.stderr
        self._notebook = _notebook_display() if enabled else None
        self._terminal = (
            enabled
            and self._notebook is None
            and self._stream.isatty()
        )
        self._dashboard: _NotebookDashboard | None = None
        self._current = None

    def _publish(
        self,
        results: pl.DataFrame | None,
        status: str = "Running",
        *,
        heartbeat: bool = False,
        row: TrialRow | None = None,
        final: bool = False,
    ) -> None:
        if not self.enabled:
            return

        now = perf_counter()
        trial, config, start = self._current or (None, None, None)

        if row is not None and self._notebook is None:
            trial, config, start = None, None, None

        trial_elapsed = None if start is None else now - start

        rows, best = _history(results, self.objective, self.direction)

        if self._notebook is not None:
            overview = _DASHBOARD.overview(_overview_data(
                rows, best,
                method=self.method,
                objective=self.objective,
                direction=self.direction,
                total=self.total,
                elapsed=now - self.started,
                status=status,
                trial_elapsed=trial_elapsed if row is None else None,
            ))
            active = _active_data(
                trial, self.total,
                config=config,
                status=status if row is None else row["status"].title(),
                trial_elapsed=(
                    trial_elapsed
                    if row is None
                    else row.get("trial_seconds", trial_elapsed)
                ),
                timeout=self.timeout,
            )

            if self._dashboard is None:
                self._dashboard = _NotebookDashboard(
                    self.objective, self._candidates,
                    total=self.total,
                )
                self._dashboard.update(overview, rows, best, active=active)
                self._notebook(self._dashboard.widget)

            else:
                self._dashboard.update(overview, rows, best, active=active)

            return

        if self._terminal:
            width = max(10, get_terminal_size((100, 24)).columns - 1)
            size = 16
            filled = int(size * len(rows) / max(1, self.total))
            bar = '[' + '=' * filled + '-' * (size - filled) + ']'
            active = (
                f" | trial {trial}: {_duration(trial_elapsed)}"
                if trial is not None
                else ""
            )

            if trial is not None and self.timeout is not None:
                remaining = max(0., self.timeout - (trial_elapsed or 0.))
                active += f" | trial timeout: {_duration(remaining)} remaining"

            best_score = _score(
                None if best is None
                else best[self.objective]
            )
            line = (
                f"{len(rows)}/{self.total} {bar} {status} | "
                f"{self.objective}={best_score}{active}"
            )
            print(
                '\r' + line[:width].ljust(width),
                end='\n' if final else '',
                file=self._stream,
                flush=True,
            )

        elif not heartbeat:
            if row is not None:
                duration = _duration(row['trial_seconds'])
                score = _score(row.get(self.objective))
                message = (
                    f"[{row['trial']}/{self.total}] {row['status']} in "
                    f"{duration}; {self.objective}={score}"
                )

            elif trial is not None:
                trial_label = "Fitting" if status == "Running" else status
                message = f"[{trial}/{self.total}] {trial_label}"

                if status == "Running":
                    message += " | " + " | ".join(
                        f"{name}: {value}"
                        for name, value in _configuration(config)
                    )

            else:
                message = f"[{len(rows)}/{self.total}] {status}"

            print(message, file=self._stream, flush=True)

    @contextmanager
    def trial(
        self,
        trial: int,
        config: Mapping[str, object],
        results: pl.DataFrame | None,
        start: float,
    ) -> Iterator[None]:
        if not self.enabled:
            yield

            return

        self._current = trial, config, start
        self._publish(results)
        stopped = Event()

        def refresh() -> None:
            while not stopped.wait(1.):
                self._publish(results, heartbeat=True)

        thread = None

        if self._notebook is not None or self._terminal:
            thread = Thread(target=refresh, daemon=True)
            thread.start()

        try:
            yield

        finally:
            stopped.set()

            if thread is not None:
                thread.join()

    def completed(
        self,
        results: pl.DataFrame | None,
        row: TrialRow,
    ) -> None:
        # Retain the finished trial panel until its successor starts.
        try:
            self._publish(results, row=row)

        finally:
            self._current = None

    def finish(
        self,
        results: pl.DataFrame | None,
        status: str,
    ) -> None:
        self._publish(results, status=status, final=True)
