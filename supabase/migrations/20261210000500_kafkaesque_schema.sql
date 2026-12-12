BEGIN;

CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS btree_gist WITH SCHEMA extensions;
CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA extensions;
-- Resolve btree_gist whether previously installed in public or extensions.
SET LOCAL search_path = pg_catalog, extensions, public;
CREATE SCHEMA kafkaesque;
REVOKE ALL ON SCHEMA kafkaesque
FROM PUBLIC, anon, authenticated, service_role, study_client;

CREATE TABLE kafkaesque.environments (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK (btrim(name) <> '')
);

CREATE TABLE kafkaesque.modalities (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK (btrim(name) <> '')
);

CREATE TABLE kafkaesque.subjects (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK (btrim(name) <> '')
);

CREATE TABLE kafkaesque.presences (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    subject_id INTEGER NOT NULL
        REFERENCES kafkaesque.subjects(id) ON DELETE RESTRICT,
    start TIMESTAMP NOT NULL CHECK (isfinite(start)),
    "end" TIMESTAMP CHECK ("end" IS NULL OR isfinite("end")),
    presence_interval TSRANGE GENERATED ALWAYS AS (
        tsrange(start, "end", '[]')
    ) STORED,
    CHECK ("end" IS NULL OR start < "end"),
    CONSTRAINT presences_no_overlap
        EXCLUDE USING gist (
            subject_id WITH =, presence_interval WITH &&
        )
);

CREATE TABLE kafkaesque.occurrences (
    uuid UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    occurred_at TIMESTAMP NOT NULL CHECK (isfinite(occurred_at)),
    environment_id INTEGER NOT NULL
        REFERENCES kafkaesque.environments(id) ON DELETE RESTRICT,
    modality_id INTEGER NOT NULL
        REFERENCES kafkaesque.modalities(id) ON DELETE RESTRICT,
    subject_id INTEGER NOT NULL
        REFERENCES kafkaesque.subjects(id) ON DELETE RESTRICT,
    ka_score NUMERIC NOT NULL CHECK (
        (ka_score BETWEEN 1 AND 10 AND ka_score = trunc(ka_score))
        OR ka_score = 'Infinity'::NUMERIC
    ),
    testimony TEXT NOT NULL CHECK (btrim(testimony) <> ''),
    submitted_by UUID NOT NULL
        REFERENCES auth.users(id) ON DELETE RESTRICT,
    submitted_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE kafkaesque.changepoints (
    timestamp TIMESTAMP PRIMARY KEY CHECK (isfinite(timestamp)),
    testimony TEXT
);

-- SHA-256 avoids B-tree index tuple limits for long testimonies. A theoretical
-- hash collision would reject a distinct testimony; no silent deduplication.
DO $$
DECLARE
    v_extension_schema NAME;
BEGIN
    SELECT n.nspname INTO STRICT v_extension_schema
    FROM pg_catalog.pg_extension e
    JOIN pg_catalog.pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname = 'pgcrypto';
    EXECUTE format(
        'CREATE UNIQUE INDEX occurrences_no_duplicates ON '
        'kafkaesque.occurrences (occurred_at, environment_id, '
        'modality_id, subject_id, ka_score, %I.digest(testimony, '
        '''sha256''))',
        v_extension_schema
    );
END;
$$;

CREATE INDEX occurrences_occurred_at_idx
    ON kafkaesque.occurrences(occurred_at);
CREATE INDEX occurrences_subject_occurred_at_idx
    ON kafkaesque.occurrences(subject_id, occurred_at);
CREATE INDEX occurrences_submitted_by_idx
    ON kafkaesque.occurrences(submitted_by);
CREATE INDEX occurrences_environment_idx
    ON kafkaesque.occurrences(environment_id);
CREATE INDEX occurrences_modality_idx
    ON kafkaesque.occurrences(modality_id);

-- Closed intervals match the original migration; adjacent intervals that share
-- an endpoint overlap. No occurrence-presence cross-check: exposure is optional
-- and collaborative, and can be revised independently.

-- Fail closed before the study registry is populated by trusted provisioning.
ALTER TABLE kafkaesque.environments ENABLE ROW LEVEL SECURITY;
ALTER TABLE kafkaesque.modalities ENABLE ROW LEVEL SECURITY;
ALTER TABLE kafkaesque.subjects ENABLE ROW LEVEL SECURITY;
ALTER TABLE kafkaesque.presences ENABLE ROW LEVEL SECURITY;
ALTER TABLE kafkaesque.occurrences ENABLE ROW LEVEL SECURITY;
ALTER TABLE kafkaesque.changepoints ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON ALL TABLES IN SCHEMA kafkaesque
FROM PUBLIC, anon, authenticated, service_role, study_client;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA kafkaesque
FROM PUBLIC, anon, authenticated, service_role, study_client;

COMMIT;
