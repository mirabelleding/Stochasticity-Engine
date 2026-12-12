import logging
from datetime import date, datetime
from math import inf

from stochasticity_engine.core._types import RecordsInput
from stochasticity_engine.core.inputs import to_polars
from supabase import Client

logger = logging.getLogger(__name__)


def submit_records(
    client: Client,
    records: RecordsInput,
    *,
    schema: str,
    table: str,
) -> list[dict]:
    """
    Submit records atomically to a registered study table.

    Reference resolution, authorization and data validation
    are performed by the database.
    """
    payload = (
        [dict(record) for record in records]
        if isinstance(records, (list, tuple))
        else to_polars(records).to_dicts()
    )

    for record in payload:
        for key, value in record.items():
            if isinstance(value, (datetime, date)):
                record[key] = value.isoformat()

            elif isinstance(value, float) and value == inf:
                record[key] = "inf"

    inserted = client.rpc(
        "submit_records",
        {
            "p_schema": schema,
            "p_table": table,
            "p_records": payload,
        },
    ).execute().data

    logger.info(
        "%s.%s: %d records inserted successfully.",
        schema, table, len(inserted),
    )

    return inserted