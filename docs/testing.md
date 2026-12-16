# Testing

The library tests cover numerical correctness, inference, simulation, forecasting and model evaluation.

## Environment setup

From the repository root, using [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked --all-extras
```

## Library tests

From the repository root:

```bash
uv run --no-sync pytest
```

All tests, including computationally intensive tests, run by default. To
exclude intensive tests during development:

```bash
uv run --no-sync pytest -m 'not intensive'
```

Coverage is configured in `pyproject.toml`, with branch coverage enabled
and a minimum overall coverage threshold of 95%. Numba-compiled kernels are
excluded from coverage measurement because native machine code execution
cannot be reliably traced by coverage.py. These kernels remain subject to
numerical and integration tests.

The terminal report identifies uncovered code, and the HTML report is
available at `htmlcov/index.html` after a full test run.

## Pytest options

Useful pytest options:

| Option | Description |
| --- | --- |
| `-v` | Display individual test names and results. |
| `-x` | Stop after the first failure. |
| `-k EXPRESSION` | Select tests by name. |
| `-m EXPRESSION` | Select tests by marker. |
| `-rs` | Display reasons for skipped tests. |
| `--lf` | Rerun tests that failed in the previous run. |
| `--durations=10` | Report the ten slowest tests. |

## Continuous integration

`lib-tests.yml` runs the library suite across Python 3.11–3.14, including intensive tests and coverage reporting.
