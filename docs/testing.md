# Testing

Stochasticity Engine maintains separate test suites for the computational
library and the backend. The library tests cover numerical correctness,
inference, simulation, forecasting and model evaluation. The backend tests
exercise database integrity, authentication, study-level authorization and
record submission against a local Supabase instance.

## Environment setup

Requirements:

- Python 3.11 or later (Python 3.14 is used in the examples).
- [uv](https://docs.astral.sh/uv/) for dependency and environment management.
- Docker and the [Supabase CLI](https://supabase.com/docs/guides/local-development/cli/getting-started)
  for backend integration tests.

Run the following commands from the repository root. If another virtual
environment is active, deactivate it first.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install -e './lib[plot,dev]' -e ./backend
uv pip install pytest-cov 'psycopg[binary]'
```

Both packages are installed in editable mode into a shared repository-level
virtual environment. Reactivate `.venv` when starting a new terminal session.
The `--active --no-sync` arguments used below retain this shared environment
without synchronizing it against either component's individual dependencies.

## Library tests

From the repository root:

```bash
cd lib
uv run --active --no-sync pytest
```

All tests, including computationally intensive tests, run by default. To
exclude intensive tests during development:

```bash
uv run --active --no-sync pytest -m 'not intensive'
```

Coverage is configured in `lib/pyproject.toml`, with branch coverage enabled
and a minimum overall coverage threshold of 95%. Numba-compiled kernels are
excluded from coverage measurement because native machine code execution
cannot be reliably traced by coverage.py. These kernels remain subject to
numerical and integration tests.

The terminal report identifies uncovered code, and the HTML report is
available at `lib/htmlcov/index.html` after a full test run.

## Backend integration tests

The backend suite requires Docker and the Supabase CLI, with the Docker
daemon running.

From the repository root:

```bash
cd backend
bash tests/scripts/db.sh
uv run --active --no-sync pytest
```

The startup script launches the local Supabase stack and, on macOS,
starts Docker Desktop if necessary.

**Warning:** The test suite resets the local database, including all
existing data and Auth users. Tests must run serially against a local
instance.

Fixtures automatically apply migrations, provision test users, bootstrap
Kafkaesque and configure study memberships.

Ensure `kafkaesque` is included in `[api].schemas` in
`supabase/config.toml`, while `private` remains unexposed.
Restart Supabase after configuration changes.

The local stack remains running after testing. To stop it, run
`supabase stop` from the repository root.

## Pytest options

The following options apply to both test suites:

| Option | Description |
| --- | --- |
| `-v` | Display individual test names and results. |
| `-x` | Stop after the first failure. |
| `-k EXPRESSION` | Select tests by name. |
| `-m EXPRESSION` | Select tests by marker. |
| `-rs` | Display reasons for skipped tests. |
| `--lf` | Rerun tests that failed in the previous run. |
| `--durations=10` | Report the ten slowest tests. |

For example, from `backend/`:

```bash
uv run --active --no-sync pytest -k changepoints -xv
```

## Continuous integration

The repository uses separate GitHub Actions workflows for the library and
backend:

- `lib-tests.yml`: runs the library suite across Python 3.11–3.14, including
  intensive tests and coverage reporting.
- `backend-tests.yml`: starts an isolated Supabase stack on the CI runner,
  runs the backend integration suite and stops the stack after testing.

The workflows may use independent environments even though local development
uses a shared virtual environment.