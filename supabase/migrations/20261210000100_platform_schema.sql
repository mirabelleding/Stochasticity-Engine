BEGIN;

CREATE SCHEMA IF NOT EXISTS private;
REVOKE ALL ON SCHEMA private
FROM PUBLIC, anon, authenticated, service_role;
-- Optional direct PostgreSQL logins inherit this role, not application roles.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_catalog.pg_roles
        WHERE rolname = 'study_client'
    ) THEN
        CREATE ROLE study_client NOLOGIN INHERIT;
    END IF;

    IF EXISTS (
        SELECT 1
        FROM pg_catalog.pg_roles
        WHERE rolname = 'study_client'
            AND (
                rolcanlogin OR NOT rolinherit OR rolsuper OR rolcreaterole
                OR rolcreatedb OR rolreplication OR rolbypassrls
            )
    ) THEN
        RAISE EXCEPTION 'Unsafe study_client role attributes';
    END IF;
END;
$$;
GRANT USAGE ON SCHEMA private, public TO authenticated, study_client;

GRANT CONNECT ON DATABASE postgres TO study_client;
CREATE TYPE private.study_role AS ENUM ('admin', 'contributor', 'reader');
CREATE TYPE private.access_mode AS ENUM (
    'restricted', 'unrestricted', 'ownership_based'
);

CREATE TABLE private.studies (
    schema_name NAME PRIMARY KEY,
    name TEXT NOT NULL CHECK (btrim(name) <> ''),
    description TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (schema_name::TEXT ~ '^[a-z][a-z0-9_]*$'),
    CHECK (schema_name::TEXT NOT IN (
        'public', 'private', 'auth', 'storage', 'extensions',
        'realtime', 'graphql', 'graphql_public', 'vault',
        'supabase_migrations'
    )),
    CHECK (schema_name::TEXT !~ '^pg_')
);

CREATE TABLE private.study_members (
    schema_name NAME NOT NULL
        REFERENCES private.studies(schema_name) ON DELETE CASCADE,
    user_id UUID NOT NULL
        REFERENCES auth.users(id) ON DELETE RESTRICT,
    role private.study_role NOT NULL,
    PRIMARY KEY (schema_name, user_id)
);
CREATE INDEX study_members_user_idx
    ON private.study_members(user_id);

CREATE TABLE private.study_tables (
    schema_name NAME NOT NULL
        REFERENCES private.studies(schema_name) ON DELETE CASCADE,
    table_name NAME NOT NULL,
    access_mode private.access_mode NOT NULL,
    -- Actual writable database columns, not payload aliases.
    writable_columns NAME[] NOT NULL CHECK (cardinality(writable_columns) > 0),
    PRIMARY KEY (schema_name, table_name)
);

CREATE TABLE private.login_identities (
    username NAME PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE
);
REVOKE ALL ON TABLE
    private.studies,
    private.study_members,
    private.study_tables,
    private.login_identities
FROM PUBLIC, anon, authenticated, service_role, study_client;

COMMIT;
