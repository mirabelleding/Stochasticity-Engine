BEGIN;

-- Generic ingestion for registered ordinary tables. Returns the inserted rows'
-- primary keys, preserving payload order (objects support composite keys).
CREATE FUNCTION private.submit_records(
    p_schema TEXT,
    p_table TEXT,
    p_records JSONB
)
RETURNS JSONB
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    v_cfg private.study_tables%ROWTYPE;
    v_actor UUID;
    v_rel OID;
    v_record JSONB;
    v_data JSONB;
    v_field TEXT;
    v_col NAME;
    v_value JSONB;
    v_type OID;
    v_category "char";
    v_fk RECORD;
    v_fk_count INTEGER;
    v_ref JSONB;
    v_cols TEXT;
    v_expr TEXT;
    v_pk_args TEXT;
    v_pk JSONB;
    v_result JSONB := '[]'::JSONB;
    v_row INTEGER := 0;
BEGIN
    v_actor := private.actor_id();

    IF v_actor IS NULL
        OR NOT private.can_insert(p_schema::NAME, p_table::NAME)
    THEN
        RAISE EXCEPTION 'Submission not authorized'
            USING ERRCODE = '42501';
    END IF;

    -- Exact textual comparison prevents identifier truncation from selecting a target.
    SELECT * INTO STRICT v_cfg
    FROM private.study_tables
    WHERE schema_name::TEXT = p_schema AND table_name::TEXT = p_table;

    IF jsonb_typeof(p_records) IS DISTINCT FROM 'array' THEN
        RAISE EXCEPTION 'Records must be a JSON array'
            USING ERRCODE = '22023';
    END IF;

    IF jsonb_array_length(p_records) = 0 THEN
        RAISE EXCEPTION 'Records cannot be empty'
            USING ERRCODE = '22023';
    END IF;

    -- Stable relation definition throughout validation and insertion.
    EXECUTE format(
        'LOCK TABLE %I.%I IN ROW EXCLUSIVE MODE',
        p_schema, p_table
    );
    SELECT c.oid INTO STRICT v_rel
    FROM pg_catalog.pg_class c
    JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname::TEXT = p_schema
        AND c.relname::TEXT = p_table
        AND c.relkind = 'r';

    SELECT string_agg(
        format('%L, %I', a.attname, a.attname), ', ' ORDER BY k.ord
    )
    INTO v_pk_args
    FROM pg_catalog.pg_constraint c
    CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY AS k(attnum, ord)
    JOIN pg_catalog.pg_attribute a
        ON a.attrelid = c.conrelid AND a.attnum = k.attnum
    WHERE c.conrelid = v_rel AND c.contype = 'p';

    IF v_pk_args IS NULL THEN
        RAISE EXCEPTION 'Submission target requires a primary key';
    END IF;

    FOR v_record IN
        SELECT value FROM jsonb_array_elements(p_records)
    LOOP
        v_row := v_row + 1;

        IF jsonb_typeof(v_record) IS DISTINCT FROM 'object' THEN
            RAISE EXCEPTION 'Record % must be an object', v_row
                USING ERRCODE = '22023';
        END IF;
        v_data := '{}'::JSONB;

        FOR v_field, v_value IN
            SELECT key, value FROM jsonb_each(v_record)
        LOOP
            -- A payload alias such as subject is resolved using subject_id's actual FK.
            -- Raw IDs for conventional *_id foreign keys are intentionally not accepted.
            IF v_field::NAME = ANY(v_cfg.writable_columns)
                AND v_field = v_field::NAME::TEXT
            THEN
                v_col := v_field::NAME;

                IF right(v_field, 3) = '_id' AND EXISTS (
                    SELECT 1
                    FROM pg_catalog.pg_constraint c
                    JOIN pg_catalog.pg_attribute a
                        ON a.attrelid = c.conrelid
                        AND a.attnum = ANY(c.conkey)
                    WHERE c.conrelid = v_rel AND c.contype = 'f'
                        AND a.attname = v_col
                ) THEN
                    RAISE EXCEPTION 'Record %: use reference name instead of %',
                        v_row, v_field
                        USING ERRCODE = '22023';
                END IF;

            ELSIF (v_field || '_id')::NAME = ANY(v_cfg.writable_columns)
                AND v_field || '_id' = (v_field || '_id')::NAME::TEXT
            THEN
                v_col := (v_field || '_id')::NAME;

                SELECT count(*) INTO v_fk_count
                FROM pg_catalog.pg_constraint c
                JOIN pg_catalog.pg_attribute a
                    ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey)
                WHERE c.conrelid = v_rel AND c.contype = 'f'
                    AND a.attname = v_col;

                IF v_fk_count <> 1 THEN
                    RAISE EXCEPTION 'Record %: ambiguous or missing foreign key for %',
                        v_row, v_field
                        USING ERRCODE = '22023';
                END IF;

                SELECT
                    n.nspname AS ref_schema, r.relname AS ref_table,
                    ra.attname AS ref_column, r.oid AS ref_oid
                INTO v_fk
                FROM pg_catalog.pg_constraint c
                JOIN pg_catalog.pg_attribute a
                    ON a.attrelid = c.conrelid AND a.attnum = c.conkey[1]
                JOIN pg_catalog.pg_class r ON r.oid = c.confrelid
                JOIN pg_catalog.pg_namespace n ON n.oid = r.relnamespace
                JOIN pg_catalog.pg_attribute ra
                    ON ra.attrelid = c.confrelid AND ra.attnum = c.confkey[1]
                WHERE c.conrelid = v_rel AND c.contype = 'f'
                    AND cardinality(c.conkey) = 1 AND a.attname = v_col;

                IF NOT FOUND
                    OR v_fk.ref_schema::TEXT <> p_schema
                    OR NOT EXISTS (
                        SELECT 1
                        FROM private.study_tables
                        WHERE schema_name = v_fk.ref_schema
                            AND table_name = v_fk.ref_table
                    )
                THEN
                    RAISE EXCEPTION 'Record %: unsupported reference %',
                        v_row, v_field USING ERRCODE = '22023';
                END IF;

                -- Only registered same-study reference tables with a unique name column.
                IF NOT EXISTS (
                    SELECT 1
                    FROM pg_catalog.pg_constraint c
                    JOIN pg_catalog.pg_attribute a
                        ON a.attrelid = c.conrelid
                        AND a.attnum = c.conkey[1]
                    WHERE c.conrelid = v_fk.ref_oid
                        AND c.contype IN ('u', 'p')
                        AND cardinality(c.conkey) = 1 AND a.attname = 'name'
                ) THEN
                    RAISE EXCEPTION 'Reference table % requires UNIQUE(name)',
                        v_fk.ref_table;
                END IF;

                IF jsonb_typeof(v_value) = 'null' THEN
                    -- destination NOT NULL controls whether this is valid
                    v_value := 'null'::JSONB;
                ELSE
                    IF jsonb_typeof(v_value) <> 'string' THEN
                        RAISE EXCEPTION 'Record %: % must be a reference name',
                            v_row, v_field USING ERRCODE = '22023';
                    END IF;
                    BEGIN
                        EXECUTE format(
                            'SELECT to_jsonb(%I) FROM %I.%I WHERE name = '
                            '$1 FOR KEY SHARE',
                            v_fk.ref_column, v_fk.ref_schema, v_fk.ref_table
                        )
                        INTO STRICT v_ref USING (v_value #>> '{}');

                    EXCEPTION WHEN no_data_found THEN
                        RAISE EXCEPTION 'Record %: unknown %: %',
                            v_row, v_field, v_value
                            USING ERRCODE = '23503';
                    END;
                    v_value := v_ref;
                END IF;

            ELSE
                RAISE EXCEPTION 'Record %: unknown or protected field %',
                    v_row, v_field
                    USING ERRCODE = '22023';
            END IF;

            IF v_data ? v_col::TEXT THEN
                RAISE EXCEPTION 'Record %: repeated mapping for %',
                    v_row, v_col USING ERRCODE = '22023';
            END IF;

            SELECT a.atttypid, t.typcategory INTO STRICT v_type, v_category
            FROM pg_catalog.pg_attribute a
            JOIN pg_catalog.pg_type t ON t.oid = a.atttypid
            WHERE a.attrelid = v_rel AND a.attname = v_col
                AND NOT a.attisdropped;

            -- Do not silently discard timezone offsets or accept non-string text.
            IF jsonb_typeof(v_value) <> 'null' THEN
                IF v_type = 'timestamp'::regtype AND (
                    jsonb_typeof(v_value) <> 'string'
                    OR (v_value #>> '{}') !~
                        '^[0-9]{4}-[0-9]{2}-[0-9]{2}[ T]'
                        '[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?$'
                ) THEN
                    RAISE EXCEPTION 'Record %: % must be a timestamp without timezone',
                        v_row, v_field
                        USING ERRCODE = '22023';

                ELSIF v_category = 'S' AND jsonb_typeof(v_value) <> 'string' THEN
                    RAISE EXCEPTION 'Record %: % must be a string',
                        v_row, v_field
                        USING ERRCODE = '22023';

                ELSIF v_category = 'N' AND jsonb_typeof(v_value) <> 'number'
                    AND NOT (
                        v_type = 'numeric'::regtype
                        AND jsonb_typeof(v_value) = 'string'
                        AND (v_value #>> '{}') = 'inf'
                    )
                THEN
                    RAISE EXCEPTION 'Record %: % must be numeric',
                        v_row, v_field
                        USING ERRCODE = '22023';

                ELSIF v_category = 'B' AND jsonb_typeof(v_value) <> 'boolean' THEN
                    RAISE EXCEPTION 'Record %: % must be boolean',
                        v_row, v_field
                        USING ERRCODE = '22023';
                END IF;
            END IF;
            v_data := v_data || jsonb_build_object(v_col::TEXT, v_value);
        END LOOP;

        IF v_cfg.access_mode = 'ownership_based' THEN
            v_data := v_data || jsonb_build_object('submitted_by', v_actor);
        END IF;

        -- Omitted columns retain their database defaults. Explicit null remains null.
        SELECT
            string_agg(format('%I', key), ', ' ORDER BY key),
            string_agg(format('r.%I', key), ', ' ORDER BY key)
        INTO v_cols, v_expr
        FROM jsonb_object_keys(v_data) AS keys(key);

        IF v_cols IS NULL THEN
            RAISE EXCEPTION 'Record % has no fields', v_row
                USING ERRCODE = '22023';
        END IF;

        EXECUTE format(
            'INSERT INTO %I.%I (%s) SELECT %s '
            'FROM jsonb_populate_record(NULL::%I.%I, $1) AS r '
            'RETURNING jsonb_build_object(%s)',
            p_schema, p_table, v_cols, v_expr,
            p_schema, p_table, v_pk_args
        )
        INTO v_pk USING v_data;
        v_result := v_result || jsonb_build_array(v_pk);
    END LOOP;

    RETURN v_result;
END;
$$;

CREATE FUNCTION public.submit_records(
    p_schema TEXT,
    p_table TEXT,
    p_records JSONB
)
RETURNS JSONB
LANGUAGE sql
SECURITY INVOKER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT private.submit_records(p_schema, p_table, p_records);
$$;

REVOKE ALL ON FUNCTION
    private.submit_records(TEXT, TEXT, JSONB),
    public.submit_records(TEXT, TEXT, JSONB)
FROM PUBLIC, anon, authenticated, service_role, study_client;

GRANT EXECUTE ON FUNCTION
    private.submit_records(TEXT, TEXT, JSONB),
    public.submit_records(TEXT, TEXT, JSONB)
TO authenticated, study_client;

COMMIT;
