BEGIN;

CREATE FUNCTION private.create_pg_login(
    p_username TEXT,
    p_user_id UUID
)
RETURNS VOID
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = pg_catalog, pg_temp
AS $$
BEGIN
    IF p_username IS NULL
        OR p_username !~ '^study_[a-z0-9_]{1,57}$'
    THEN
        RAISE EXCEPTION 'Invalid username';
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM auth.users
        WHERE id = p_user_id
    ) THEN
        RAISE EXCEPTION 'User does not exist';
    END IF;

    EXECUTE format(
        'CREATE ROLE %I
            NOLOGIN
            INHERIT
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOREPLICATION
            NOBYPASSRLS',
        p_username
    );

    EXECUTE format(
        'GRANT study_client TO %I',
        p_username
    );

    INSERT INTO private.login_identities (
        username,
        user_id
    )
    VALUES (
        p_username,
        p_user_id
    );
END;
$$;

REVOKE ALL ON FUNCTION
    private.create_pg_login(TEXT, UUID)
FROM PUBLIC, anon, authenticated,
     service_role, study_client;

GRANT EXECUTE ON FUNCTION
    private.create_pg_login(TEXT, UUID)
TO postgres;

COMMIT;