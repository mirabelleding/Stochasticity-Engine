"""Notebook and terminal presentation of optimizer trial progress."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from html import escape
from math import isfinite
from shutil import get_terminal_size
from threading import Event, Thread
from time import perf_counter
from typing import Any, TypeAlias

import polars as pl

from stochasticity_engine.core._types import TrialRow

NotebookDisplay: TypeAlias = tuple[
    Callable[[str], Any], Callable[..., Any],
]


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
    rows = [] if results is None else list(results.iter_rows(named=True))
    rows.sort(key=lambda row: row["trial"])
    valid = [
        row for row in rows
        if row["status"] == "completed" and row.get(objective) is not None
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


def _bar(fraction: float, color: str) -> str:
    percentage = 100 * min(1., max(0., fraction))

    return (
        '<div style="height:7px;background:rgba(128,128,128,.20);'
        'border-radius:6px;overflow:hidden">'
        f'<div style="width:{percentage:.2f}%;height:100%;background:{color};'
        'border-radius:6px"></div></div>'
    )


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
) -> str:
    """Render a snapshot without mutating the results or retaining trial history."""
    rows, best = _history(results, objective, direction)
    completed = len(rows)
    trial_time = sum(row.get("trial_seconds") or 0. for row in rows)
    average = trial_time / completed if completed else None
    remaining = (
        None
        if average is None
        else max(0., (total - completed) * average - (trial_elapsed or 0.))
    )

    if status != "Running":
        remaining = None

    objective_label = escape(objective.replace("_", " ").title())
    best_score = _score(None if best is None else best[objective])

    direction_label = "Maximize" if direction > 0 else "Minimize"
    border = "1px solid rgba(128,128,128,.24)"
    section = f"border-top:{border};padding-top:12px;margin-top:14px"
    cell = (
        "padding:6px 9px;text-align:left;"
        "border-bottom:1px solid rgba(128,128,128,.15)"
    )
    colors = {"completed": "#239b70", "timeout": "#c48725", "failed": "#d65b60"}
    metrics = (
        (f"Best {objective_label}", best_score),
        (
            "Elapsed" if elapsed is not None else "Total trial time",
            _duration(elapsed if elapsed is not None else trial_time),
        ),
        ("Avg. trial", _duration(average)),
        ("Est. remaining", _duration(remaining)),
    )
    metrics_html = "".join(
        f'<div><div style="opacity:.65;font-size:12px">{label}</div>'
        '<div style="font-size:19px;font-weight:600;'
        f'font-variant-numeric:tabular-nums">{escape(value)}</div></div>'
        for label, value in metrics
    )
    html = [
        f'<div style="font-family:system-ui,sans-serif;color:inherit;max-width:950px;'
        f'border:{border};border-radius:12px;padding:16px;line-height:1.5">',
        '<div style="display:flex;justify-content:space-between;align-items:center;'
        'gap:12px">',
        '<strong style="font-size:18px">'
        f'{escape(method.title())} Optimization</strong>',
        '<span style="opacity:.7;font-size:12px">'
        f'{objective_label} · {direction_label}</span></div>',
        '<div style="display:flex;justify-content:space-between;margin:12px 0 6px">',
        f'<strong>{completed}/{total} trials finished</strong>'
        f'<span>{escape(status)}</span></div>',
        _bar(completed / max(1, total), "#239b70"),
        '<div style="display:grid;'
        'grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:10px;'
        f'margin-top:14px">{metrics_html}</div>',
    ]

    if trial is not None:
        trial_label = (
            "Fitting / evaluating"
            if status == "Running"
            else escape(status)
        )
        html.extend((
            f'<div style="{section}"><div style="display:flex;'
            'justify-content:space-between;align-items:center;gap:12px">'
            f'<strong>Trial {trial}/{total} · {trial_label}</strong>',
        ))

        if timeout is None:
            html.append(
                '<span style="font-variant-numeric:tabular-nums">'
                f'{_duration(trial_elapsed)} elapsed</span></div>'
            )

        else:
            elapsed_fraction = min(1., max(0., (trial_elapsed or 0.) / timeout))
            remaining_timeout = max(0., timeout - (trial_elapsed or 0.))
            color = (
                "#239b70"
                if elapsed_fraction < .5
                else "#c48725"
                if elapsed_fraction < .85
                else "#d65b60"
            )
            html.append(
                '<span style="opacity:.65;font-size:12px;font-style:italic;'
                'text-align:right;font-variant-numeric:tabular-nums">'
                f'trial timeout: {_duration(remaining_timeout)} '
                'remaining</span></div>'
            )
            html.append(_bar(elapsed_fraction, color))

        html.append(
            '<dl style="display:grid;grid-template-columns:max-content 1fr;gap:4px '
            '14px;font-size:12px;margin-bottom:0">',
        )
        html.extend(
            (
                f'<dt style="opacity:.65">{escape(name)}</dt>'
                '<dd style="margin:0;overflow-wrap:anywhere">'
                f'{escape(value)}</dd>'
            )
            for name, value in _configuration(config)
        )
        html.append('</dl></div>')

    if rows:
        headings = "Trial", objective_label, "Fit time", "Duration", "Status"
        html.extend((
            f'<div style="{section}"><strong>Trial history</strong>',
            '<div style="max-height:340px;overflow:auto;margin-top:6px">',
            '<table style="width:100%;border-collapse:collapse;font-size:12px;'
            'font-variant-numeric:tabular-nums">',
            '<thead><tr>' + ''.join(
                f'<th style="{cell}">{name}</th>'
                for name in headings
            ) + '</tr></thead><tbody>',
        ))

        for row in rows:
            winner = best is not None and row["trial"] == best["trial"]
            state = row["status"]
            label = "Best" if winner else state.title()
            color = colors.get(state, "inherit")
            weight = 600 if winner else 400
            values = (
                row["trial"],
                _score(row.get(objective)),
                _duration(row.get("fit_seconds")),
                _duration(row.get("trial_seconds")),
            )
            html.append(
                '<tr>' + ''.join(
                    f'<td style="{cell}">{escape(str(value))}</td>'
                    for value in values
                ) + f'<td style="{cell};color:{color};font-weight:{weight}">'
                f'{escape(label)}</td></tr>'
            )

        html.append('</tbody></table></div></div>')

    html.append('</div>')

    return ''.join(html)


def _notebook_display() -> NotebookDisplay | None:
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display

    except ImportError:
        return None

    shell = get_ipython()

    return (HTML, display) if getattr(
        shell,
        "kernel",
        None,
    ) is not None else None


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
    ) -> None:
        self.enabled = enabled
        self.method, self.objective, self.direction = method, objective, direction
        self.total, self.timeout = total, timeout
        self.started = perf_counter()
        self._stream = sys.stderr
        self._notebook = _notebook_display() if enabled else None
        self._terminal = (
            enabled
            and self._notebook is None
            and self._stream.isatty()
        )
        self._handle = None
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
        trial_elapsed = None if start is None else now - start

        if self._notebook is not None:
            HTML, display = self._notebook
            snapshot = HTML(render_dashboard(
                results,
                method=self.method,
                objective=self.objective,
                direction=self.direction,
                total=self.total,
                elapsed=now - self.started,
                status=status,
                trial=trial,
                config=config,
                trial_elapsed=trial_elapsed,
                timeout=self.timeout,
            ))

            if self._handle is None:
                self._handle = display(snapshot, display_id=True)

            else:
                self._handle.update(snapshot)

            return

        rows, best = _history(results, self.objective, self.direction)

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

            best_score = _score(None if best is None else best[self.objective])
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
        self._current = None
        self._publish(results, row=row)

    def finish(
        self,
        results: pl.DataFrame | None,
        status: str,
    ) -> None:
        self._publish(results, status=status, final=True)
