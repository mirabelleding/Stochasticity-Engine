BEGIN;

CREATE FUNCTION private.actor_id()
RETURNS UUID
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT CASE
        WHEN session_user = 'authenticator' THEN auth.uid()
        ELSE (
            SELECT user_id
            FROM private.login_identities
            WHERE username = session_user
        )
    END;
$$;

CREATE FUNCTION private.get_study_role(p_schema NAME)
RETURNS private.study_role
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT role
    FROM private.study_members
    WHERE schema_name = p_schema
        AND user_id = private.actor_id();
$$;

CREATE FUNCTION private.can_read(p_schema NAME)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT private.get_study_role(p_schema) IS NOT NULL;
$$;

CREATE FUNCTION private.is_admin(p_schema NAME)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT coalesce(private.get_study_role(p_schema) = 'admin', false);
$$;

CREATE FUNCTION private.can_insert(p_schema NAME, p_table NAME)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT coalesce((
        SELECT CASE private.get_study_role(p_schema)
            WHEN 'admin' THEN true
            WHEN 'contributor' THEN access_mode <> 'restricted'
            ELSE false
        END
        FROM private.study_tables
        WHERE schema_name = p_schema AND table_name = p_table
    ), false);
$$;

CREATE FUNCTION private.can_modify(
    p_schema NAME,
    p_table NAME,
    p_submitted_by UUID DEFAULT NULL
)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT coalesce((
        SELECT CASE private.get_study_role(p_schema)
            WHEN 'admin' THEN true
            WHEN 'contributor' THEN CASE access_mode
                WHEN 'unrestricted' THEN true
                WHEN 'ownership_based' THEN p_submitted_by = private.actor_id()
                ELSE false
            END
            ELSE false
        END
        FROM private.study_tables
        WHERE schema_name = p_schema AND table_name = p_table
    ), false);
$$;

-- Trusted provisioning only: application admins are not PostgreSQL schema owners.
CREATE FUNCTION private.register_study(
    p_schema NAME,
    p_name TEXT,
    p_admin UUID,
    p_description TEXT DEFAULT NULL
)
RETURNS VOID
LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_catalog.pg_namespace
        WHERE nspname = p_schema
    ) THEN
        RAISE EXCEPTION 'Study schema does not exist: %', p_schema;
    END IF;

    INSERT INTO private.studies(schema_name, name, description)
    VALUES (p_schema, p_name, p_description);
    INSERT INTO private.study_members(schema_name, user_id, role)
    VALUES (p_schema, p_admin, 'admin');
END;
$$;

-- All membership mutations serialize on the study row, including last-admin checks.
CREATE FUNCTION private.set_study_member(
    p_schema NAME,
    p_user_id UUID,
    p_role private.study_role
)
RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
BEGIN
    IF NOT private.is_admin(p_schema) THEN
        RAISE EXCEPTION 'Study administrator required'
            USING ERRCODE = '42501';
    END IF;

    -- A no-op UPDATE also forces serialization failure under repeatable read.
    UPDATE private.studies
    SET name = name
    WHERE schema_name = p_schema;

    IF NOT private.is_admin(p_schema) THEN
        RAISE EXCEPTION 'Study administrator required'
            USING ERRCODE = '42501';
    END IF;

    IF p_role IS NULL THEN
        DELETE FROM private.study_members
        WHERE schema_name = p_schema AND user_id = p_user_id;

    ELSE
        INSERT INTO private.study_members(schema_name, user_id, role)
        VALUES (p_schema, p_user_id, p_role)
        ON CONFLICT (schema_name, user_id) DO UPDATE
        SET role = EXCLUDED.role;
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM private.study_members
        WHERE schema_name = p_schema AND role = 'admin'
    ) THEN
        RAISE EXCEPTION 'A study must retain at least one administrator'
            USING ERRCODE = '23514';
    END IF;
END;
$$;

CREATE FUNCTION private.list_studies()
RETURNS TABLE(
    schema_name NAME,
    name TEXT,
    description TEXT,
    role private.study_role
)
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT s.schema_name, s.name, s.description, m.role
    FROM private.studies s
    JOIN private.study_members m USING (schema_name)
    WHERE m.user_id = private.actor_id()
    ORDER BY s.schema_name;
$$;

CREATE FUNCTION private.list_study_members(p_schema NAME)
RETURNS TABLE(user_id UUID, role private.study_role)
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
BEGIN
    IF NOT private.is_admin(p_schema) THEN
        RAISE EXCEPTION 'Study administrator required'
            USING ERRCODE = '42501';
    END IF;

    RETURN QUERY
    SELECT m.user_id, m.role
    FROM private.study_members m
    WHERE m.schema_name = p_schema
    ORDER BY m.user_id;
END;
$$;

-- Provision a table using trusted registry data.
-- Re-run after changing its mode or columns.
CREATE FUNCTION private.configure_table(p_schema NAME, p_table NAME)
RETURNS VOID
LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    v_cfg private.study_tables%ROWTYPE;
    v_rel OID;
    v_cols TEXT;
    v_owner TEXT;
    v_col NAME;
BEGIN
    SELECT * INTO STRICT v_cfg
    FROM private.study_tables
    WHERE schema_name = p_schema AND table_name = p_table;

    SELECT c.oid INTO STRICT v_rel
    FROM pg_catalog.pg_class c
    JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = p_schema
        AND c.relname = p_table
        AND c.relkind = 'r';

    IF (
        SELECT count(DISTINCT x)
        FROM unnest(v_cfg.writable_columns) x
    ) <> cardinality(v_cfg.writable_columns) THEN
        RAISE EXCEPTION 'Duplicate writable columns';
    END IF;

    FOREACH v_col IN ARRAY v_cfg.writable_columns LOOP
        IF v_col IN ('submitted_by', 'submitted_at') OR NOT EXISTS (
            SELECT 1
            FROM pg_catalog.pg_attribute a
            WHERE a.attrelid = v_rel AND a.attname = v_col
                AND a.attnum > 0 AND NOT a.attisdropped
                AND a.attgenerated = '' AND a.attidentity = ''
        ) THEN
            RAISE EXCEPTION 'Invalid writable column: %', v_col;
        END IF;
    END LOOP;

    IF v_cfg.access_mode = 'ownership_based' AND NOT EXISTS (
        SELECT 1
        FROM pg_catalog.pg_attribute
        WHERE attrelid = v_rel AND attname = 'submitted_by'
            AND atttypid = 'uuid'::regtype
            AND attnotnull AND NOT attisdropped
    ) THEN
        RAISE EXCEPTION 'Ownership-based tables require submitted_by UUID NOT NULL';
    END IF;

    SELECT string_agg(format('%I', x), ', ') INTO v_cols
    FROM unnest(v_cfg.writable_columns) x;
    v_owner := CASE
        WHEN v_cfg.access_mode = 'ownership_based' THEN 'submitted_by'
        ELSE 'NULL::uuid'
    END;

    EXECUTE format(
        'REVOKE ALL ON SCHEMA %I FROM PUBLIC, anon, authenticated, '
        'service_role, study_client',
        p_schema
    );
    EXECUTE format(
        'GRANT USAGE ON SCHEMA %I TO authenticated, study_client',
        p_schema
    );
    EXECUTE format(
        'ALTER TABLE %I.%I ENABLE ROW LEVEL SECURITY',
        p_schema, p_table
    );
    EXECUTE format(
        'REVOKE ALL ON TABLE %I.%I FROM PUBLIC, anon, authenticated, '
        'service_role, study_client',
        p_schema, p_table
    );

    -- Table-level REVOKE does not remove historical column-level grants.
    FOR v_col IN
        SELECT attname
        FROM pg_catalog.pg_attribute
        WHERE attrelid = v_rel AND attnum > 0 AND NOT attisdropped
    LOOP
        EXECUTE format(
            'REVOKE ALL (%I) ON TABLE %I.%I FROM PUBLIC, anon, '
            'authenticated, service_role, study_client',
            v_col, p_schema, p_table
        );
    END LOOP;

    EXECUTE format(
        'GRANT SELECT, DELETE ON TABLE %I.%I TO authenticated, '
        'study_client',
        p_schema, p_table
    );
    EXECUTE format(
        'GRANT UPDATE (%s) ON TABLE %I.%I TO authenticated, study_client',
        v_cols, p_schema, p_table
    );

    -- No direct INSERT: all insertions go through the generic RPC.
    EXECUTE format(
        'DROP POLICY IF EXISTS study_read ON %I.%I',
        p_schema, p_table
    );
    EXECUTE format(
        'DROP POLICY IF EXISTS study_update ON %I.%I',
        p_schema, p_table
    );
    EXECUTE format(
        'DROP POLICY IF EXISTS study_delete ON %I.%I',
        p_schema, p_table
    );

    EXECUTE format(
        'CREATE POLICY study_read ON %I.%I FOR SELECT TO authenticated, '
        'study_client USING ((SELECT private.can_read(%L::name)))',
        p_schema, p_table, p_schema
    );

    EXECUTE format(
        'CREATE POLICY study_update ON %I.%I FOR UPDATE TO '
        'authenticated, study_client USING '
        '(private.can_modify(%L::name,%L::name,%s)) WITH CHECK '
        '(private.can_modify(%L::name,%L::name,%s))',
        p_schema, p_table,
        p_schema, p_table, v_owner,
        p_schema, p_table, v_owner
    );

    EXECUTE format(
        'CREATE POLICY study_delete ON %I.%I FOR DELETE TO '
        'authenticated, study_client USING '
        '(private.can_modify(%L::name,%L::name,%s))',
        p_schema, p_table, p_schema, p_table, v_owner
    );
END;
$$;

-- Public wrappers stay SECURITY INVOKER; privileged implementations are not exposed.
CREATE FUNCTION public.set_study_member(
    p_schema TEXT,
    p_user_id UUID,
    p_role TEXT DEFAULT NULL
)
RETURNS VOID
LANGUAGE sql
SECURITY INVOKER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT private.set_study_member(
        p_schema::NAME, p_user_id, p_role::private.study_role
    );
$$;

CREATE FUNCTION public.list_studies()
RETURNS TABLE(schema_name TEXT, name TEXT, description TEXT, role TEXT)
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT s.schema_name::TEXT, s.name, s.description, s.role::TEXT
    FROM private.list_studies() s;
$$;

CREATE FUNCTION public.list_study_members(p_schema TEXT)
RETURNS TABLE(user_id UUID, role TEXT)
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT m.user_id, m.role::TEXT
    FROM private.list_study_members(p_schema::NAME) m;
$$;

REVOKE ALL ON FUNCTION
    private.actor_id(),
    private.get_study_role(NAME),
    private.can_read(NAME),
    private.is_admin(NAME),
    private.can_insert(NAME, NAME),
    private.can_modify(NAME, NAME, UUID),
    private.register_study(NAME, TEXT, UUID, TEXT),
    private.configure_table(NAME, NAME),
    private.set_study_member(NAME, UUID, private.study_role),
    private.list_studies(),
    private.list_study_members(NAME)
FROM PUBLIC, anon, authenticated, service_role, study_client;

GRANT EXECUTE ON FUNCTION
    private.actor_id(),
    private.get_study_role(NAME),
    private.can_read(NAME),
    private.is_admin(NAME),
    private.can_insert(NAME, NAME),
    private.can_modify(NAME, NAME, UUID),
    private.set_study_member(NAME, UUID, private.study_role),
    private.list_studies(),
    private.list_study_members(NAME)
TO authenticated, study_client;
REVOKE ALL ON FUNCTION
    public.set_study_member(TEXT, UUID, TEXT),
    public.list_studies(),
    public.list_study_members(TEXT)
FROM PUBLIC, anon, authenticated, service_role, study_client;

GRANT EXECUTE ON FUNCTION
    public.set_study_member(TEXT, UUID, TEXT),
    public.list_studies(),
    public.list_study_members(TEXT)
TO authenticated, study_client;

COMMIT;
