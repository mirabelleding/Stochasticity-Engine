from datetime import datetime
from functools import partial
from math import inf

import polars as pl
import pytest
from backend.database.submit import submit_records
from postgrest.exceptions import APIError
from supabase import Client

submit = partial(submit_records, schema="kafkaesque")

OCCURRENCE = {
    "occurred_at": "2026-12-01 10:00:00",
    "environment": "Office",
    "modality": "Meeting",
    "subject": "Subject A",
    "ka_score": 8,
    "testimony": "First observation.",
}
PRESENCE = {
    "subject": "Subject A",
    "start": "2026-12-01 09:00:00",
    "end": "2026-12-01 17:00:00",
}
CHANGEPOINT = {
    "timestamp": "2026-11-01 00:00:00",
    "testimony": None,
}


def table(client: Client, name: str):
    return client.schema("kafkaesque").table(name)


def rows(client: Client, name: str) -> list[dict]:
    return table(client, name).select("*").execute().data


def test_memberships(study):
    clients, users = study
    members = clients["admin"].rpc(
        "list_study_members", {"p_schema": "kafkaesque"},
    ).execute().data
    assert {m["user_id"]: m["role"] for m in members} == {
        users["admin"]: "admin",
        users["contributor"]: "contributor",
        users["other_contributor"]: "contributor",
        users["reader"]: "reader",
    }
    assert clients["outsider"].rpc("list_studies").execute().data == []


def test_changepoints(clients):
    admin = clients["admin"]
    inserted = submit(
        admin,
        pl.DataFrame([
            CHANGEPOINT,
            {
                "timestamp": "2026-12-01 12:30:00",
                "testimony": "Structural change.",
            },
        ]).with_columns(pl.col("timestamp").str.to_datetime()),
        table="changepoints",
    )
    assert len(inserted) == 2
    actual = (
        table(admin, "changepoints")
        .select("*")
        .order("timestamp")
        .execute().data
    )
    assert actual[0]["testimony"] is None
    assert actual[1]["testimony"] == "Structural change."
    assert datetime.fromisoformat(actual[1]["timestamp"]) == datetime(
        2026, 12, 1, 12, 30
    )

    with pytest.raises(APIError) as error:
        submit(admin, [CHANGEPOINT], table="changepoints")

    assert error.value.code == "23505"
    assert len(rows(clients["reader"], "changepoints")) == 2


def test_occurrence_submission(clients, study):
    _, users = study
    contributor = clients["contributor"]
    records = [
        OCCURRENCE,
        {
            **OCCURRENCE,
            "ka_score": inf,
            "testimony": "Long testimony. " * 500,
        },
        {**OCCURRENCE, "testimony": "Different testimony."},
    ]
    inserted = submit(contributor, records, table="occurrences")
    actual = rows(clients["reader"], "occurrences_v")

    assert len(inserted) == len(actual) == 3
    assert {r["testimony"] for r in actual} == {
        r["testimony"] for r in records
    }
    assert all(r["submitted_by"] == users["contributor"] for r in actual)
    assert all(r["submitted_at"] is not None for r in actual)
    assert all(r["subject"] == "Subject A" for r in actual)


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({}, "23505"),
        ({"subject": "Unknown"}, "23503"),
        ({"ka_score": 11}, "23514"),
        ({"submitted_by": "00000000-0000-4000-8000-000000000000"}, "22023"),
        ({"occurred_at": "2026-12-01T10:00:00+00:00"}, "22023"),
    ],
)
def test_occurrence_rollback(clients, overrides, code):
    contributor = clients["contributor"]
    submit(contributor, [OCCURRENCE], table="occurrences")

    with pytest.raises(APIError) as error:
        submit(
            contributor,
            [
                {**OCCURRENCE, "testimony": "Must roll back."},
                {**OCCURRENCE, **overrides},
            ],
            table="occurrences",
        )

    assert error.value.code == code
    assert [r["testimony"] for r in rows(contributor, "occurrences")] == [
        OCCURRENCE["testimony"]
    ]


def test_presences(clients):
    contributor = clients["contributor"]
    submit(contributor, [PRESENCE], table="presences")
    ongoing = {
        **PRESENCE, "subject": "Subject B", "end": None,
    }
    overlap = {**PRESENCE, "start": "2026-12-01 10:00:00"}

    with pytest.raises(APIError) as error:
        submit(contributor, [ongoing, overlap], table="presences")

    assert error.value.code == "23P01"
    assert len(rows(contributor, "presences")) == 1

    submit(contributor, [ongoing], table="presences")
    actual = rows(clients["reader"], "presences_v")
    assert len(actual) == 2

    ongoing = next(r for r in actual if r["subject"] == "Subject B")
    assert ongoing["end"] is None


@pytest.mark.parametrize(
    ("role", "name", "record"),
    [
        ("contributor", "subjects", {"name": "Subject C"}),
        ("contributor", "changepoints", CHANGEPOINT),
        ("reader", "occurrences", OCCURRENCE),
        ("reader", "presences", PRESENCE),
        ("outsider", "occurrences", OCCURRENCE),
    ],
)
def test_submission_permissions(clients, role, name, record):
    with pytest.raises(APIError) as error:
        submit(clients[role], [record], table=name)

    assert error.value.code == "42501"


def test_occurrence_ownership(clients):
    owner = clients["contributor"]
    other = clients["other_contributor"]
    key = submit(owner, [OCCURRENCE], table="occurrences")[0]["uuid"]

    assert len(rows(other, "occurrences")) == 1
    assert rows(clients["outsider"], "occurrences") == []

    for client in (other, clients["reader"]):
        table(client, "occurrences").update({"testimony": "Denied"}).eq(
            "uuid", key
        ).execute()
        table(client, "occurrences").delete().eq("uuid", key).execute()
        assert (
            rows(owner, "occurrences")[0]["testimony"]
            == OCCURRENCE["testimony"]
        )

    table(owner, "occurrences").update({"testimony": "Corrected"}).eq(
        "uuid", key
    ).execute()
    assert rows(owner, "occurrences")[0]["testimony"] == "Corrected"

    table(owner, "occurrences").delete().eq("uuid", key).execute()
    assert rows(owner, "occurrences") == []


def test_shared_presence(clients):
    contributor = clients["contributor"]
    other = clients["other_contributor"]
    key = submit(contributor, [PRESENCE], table="presences")[0]["id"]

    table(other, "presences").update({"end": None}).eq("id", key).execute()
    assert rows(contributor, "presences_v")[0]["end"] is None

    table(other, "presences").delete().eq("id", key).execute()
    assert rows(contributor, "presences") == []


def test_last_admin(study):
    clients, users = study
    admin = clients["admin"]

    with pytest.raises(APIError) as error:
        admin.rpc(
            "set_study_member",
            {
                "p_schema": "kafkaesque",
                "p_user_id": users["admin"],
                "p_role": "reader",
            },
        ).execute()

    assert error.value.code == "23514"
    studies = admin.rpc("list_studies").execute().data

    assert any(
        s["schema_name"] == "kafkaesque" and s["role"] == "admin"
        for s in studies
    )


def test_reference_rollback(clients):
    admin = clients["admin"]

    with pytest.raises(APIError) as error:
        submit(
            admin, [{"name": "Subject C"}, {"name": "Subject A"}],
            table="subjects",
        )

    assert error.value.code == "23505"
    assert {r["name"] for r in rows(admin, "subjects")} == {
        "Subject A", "Subject B",
    }
