BEGIN;

-- Provisioning is separate because a fresh local/remote database may have no
-- auth users. Run scripts/bootstrap_kafkaesque.sql once an admin exists.
CREATE FUNCTION private.configure_kafkaesque(p_admin UUID)
RETURNS VOID
LANGUAGE plpgsql
SET search_path = pg_catalog, pg_temp
AS $$
BEGIN
    PERFORM private.register_study(
        'kafkaesque', 'Kafkaesque', p_admin,
        'Kafkaesque occurrence and exposure study'
    );

    INSERT INTO private.study_tables(
        schema_name, table_name, access_mode, writable_columns
    )
    VALUES
        ('kafkaesque', 'environments', 'restricted', ARRAY['name']::NAME[]),
        ('kafkaesque', 'modalities', 'restricted', ARRAY['name']::NAME[]),
        ('kafkaesque', 'subjects', 'restricted', ARRAY['name']::NAME[]),
        (
            'kafkaesque', 'changepoints', 'restricted',
            ARRAY['timestamp', 'testimony']::NAME[]
        ),
        (
            'kafkaesque', 'presences', 'unrestricted',
            ARRAY['subject_id', 'start', 'end']::NAME[]
        ),
        (
            'kafkaesque', 'occurrences', 'ownership_based',
            ARRAY[
                'occurred_at', 'environment_id', 'modality_id',
                'subject_id', 'ka_score', 'testimony'
            ]::NAME[]
        );

    PERFORM private.configure_table('kafkaesque', t.table_name)
    FROM private.study_tables t
    WHERE t.schema_name = 'kafkaesque';
END;
$$;

REVOKE ALL ON FUNCTION
    private.configure_kafkaesque(UUID)
FROM PUBLIC, anon, authenticated, service_role, study_client;

NOTIFY pgrst, 'reload schema';

COMMIT;
