import os
import shlex
import subprocess
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
import pytest
from backend.database.submit import submit_records
from supabase import create_client

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "kafkaesque"
ROLES = {
    "admin": "admin",
    "contributor": "contributor",
    "other_contributor": "contributor",
    "reader": "reader",
    "outsider": None,
}
REFERENCES = {
    "environments": ["Office", "Remote"],
    "modalities": ["Meeting", "Message"],
    "subjects": ["Subject A", "Subject B"],
}


def _local_status() -> dict[str, str]:
    result = subprocess.run(
        ["supabase", "status", "-o", "env"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    values = {}

    for line in result.stdout.splitlines():
        key, separator, raw = line.partition("=")

        if separator and key.isidentifier():
            parts = shlex.split(raw)

            if len(parts) == 1:
                values[key] = parts[0]

    for key in ("API_URL", "DB_URL"):
        if urlsplit(values.get(key, "")).hostname not in (
            "localhost", "127.0.0.1", "::1"
        ):
            pytest.fail(f"Refusing to use a non-local or missing {key}.")

    return values


@pytest.fixture(scope="session")
def local_config(pytestconfig: pytest.Config) -> dict[str, str]:
    if "PYTEST_XDIST_WORKER" in os.environ:
        pytest.fail("Local database integration tests must run serially.")

    _local_status()
    subprocess.run(
        ["supabase", "db", "reset", "--local", "--no-seed"],
        cwd=ROOT, check=True,
    )
    return _local_status()


@pytest.fixture(scope="session")
def database(local_config):
    with psycopg.connect(local_config["DB_URL"], autocommit=True) as connection:
        yield connection


@pytest.fixture(scope="session")
def study(local_config, database):
    url = local_config["API_URL"]
    public_key = local_config.get("ANON_KEY") or local_config["PUBLISHABLE_KEY"]
    secret_key = local_config.get("SERVICE_ROLE_KEY") or local_config["SECRET_KEY"]
    auth_admin = create_client(url, secret_key)
    password = uuid4().hex
    users = {}
    clients = {}

    for name in ROLES:
        email = f"{name}@example.com"
        users[name] = auth_admin.auth.admin.create_user({
            "email": email,
            "password": password,
            "email_confirm": True,
        }).user.id
        clients[name] = create_client(url, public_key)
        clients[name].auth.sign_in_with_password({
            "email": email,
            "password": password,
        })

    database.execute(
        "SELECT private.configure_kafkaesque(%s::uuid)",
        (users["admin"],),
    )

    for name, role in ROLES.items():
        if name not in ("admin", "outsider"):
            clients["admin"].rpc(
                "set_study_member",
                {
                    "p_schema": SCHEMA,
                    "p_user_id": users[name],
                    "p_role": role,
                },
            ).execute()

    return clients, users


@pytest.fixture
def clients(study, database):
    clients, _ = study
    database.execute("""
        TRUNCATE kafkaesque.occurrences, kafkaesque.presences,
            kafkaesque.changepoints, kafkaesque.environments,
            kafkaesque.modalities, kafkaesque.subjects
        RESTART IDENTITY
    """)

    for table, names in REFERENCES.items():
        submit_records(
            clients["admin"], [{"name": name} for name in names],
            schema=SCHEMA, table=table,
        )

    return clients
