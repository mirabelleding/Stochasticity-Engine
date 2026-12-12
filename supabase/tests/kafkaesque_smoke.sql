-- Run on a disposable LOCAL database with the fresh migrations, BEFORE bootstrap.
-- psql -X -v ON_ERROR_STOP=1 "$LOCAL_DATABASE_URL" -f tests/kafkaesque_smoke.sql
-- This is plain SQL, not a pgTAP file. Do not run against production.
-- Fixtures and all changes are rolled back. Simulates mapped direct logins with
-- SET ROLE authenticated; real JWT/PostgREST and concurrent requests need separate tests.
BEGIN;
INSERT INTO auth.users(id,email) VALUES
 ('00000000-0000-4000-8000-000000000001','study-admin@example.invalid'),
 ('00000000-0000-4000-8000-000000000002','study-contributor@example.invalid'),
 ('00000000-0000-4000-8000-000000000003','study-reader@example.invalid'),
 ('00000000-0000-4000-8000-000000000004','study-outsider@example.invalid'),
 ('00000000-0000-4000-8000-000000000005','study-second-contributor@example.invalid');
SELECT private.configure_kafkaesque('00000000-0000-4000-8000-000000000001');
INSERT INTO private.login_identities(username,user_id) VALUES (session_user,'00000000-0000-4000-8000-000000000001');
SET LOCAL ROLE authenticated;
SELECT public.set_study_member('kafkaesque','00000000-0000-4000-8000-000000000002','contributor');
SELECT public.set_study_member('kafkaesque','00000000-0000-4000-8000-000000000003','reader');
SELECT public.set_study_member('kafkaesque','00000000-0000-4000-8000-000000000005','contributor');
SELECT public.submit_records('kafkaesque','environments','[{"name":"Office"}]');
SELECT public.submit_records('kafkaesque','modalities','[{"name":"Meeting"}]');
SELECT public.submit_records('kafkaesque','subjects','[{"name":"Subject A"}]');
DO $$ BEGIN
    BEGIN
        PERFORM public.set_study_member('kafkaesque','00000000-0000-4000-8000-000000000001','reader');
        RAISE EXCEPTION 'Last admin demotion unexpectedly succeeded';
    EXCEPTION WHEN check_violation THEN NULL; END;
END $$;
RESET ROLE;
UPDATE private.login_identities SET user_id='00000000-0000-4000-8000-000000000002' WHERE username=session_user;
SET LOCAL ROLE authenticated;
SELECT public.submit_records('kafkaesque','presences','[{"subject":"Subject A","start":"2026-12-10 09:00:00","end":"2026-12-10 17:00:00"}]');
SELECT public.submit_records('kafkaesque','occurrences','[{"occurred_at":"2026-12-10 10:00:00","environment":"Office","modality":"Meeting","subject":"Subject A","ka_score":8,"testimony":"First"}]');
DO $$
DECLARE v_base JSONB := '{"occurred_at":"2026-12-10 10:00:00","environment":"Office","modality":"Meeting","subject":"Subject A","ka_score":8,"testimony":"First"}';
BEGIN
    IF (SELECT count(*) FROM kafkaesque.occurrences) <> 1 THEN RAISE EXCEPTION 'First insertion missing'; END IF;
    BEGIN
        PERFORM public.submit_records('kafkaesque','occurrences',jsonb_build_array(v_base || '{"testimony":"Rollback"}',v_base));
        RAISE EXCEPTION 'Duplicate batch unexpectedly succeeded';
    EXCEPTION WHEN unique_violation THEN NULL; END;
    BEGIN
        PERFORM public.submit_records('kafkaesque','occurrences',jsonb_build_array(v_base || '{"testimony":"Rollback2"}',v_base || '{"subject":"Missing"}'));
        RAISE EXCEPTION 'Unknown reference unexpectedly succeeded';
    EXCEPTION WHEN foreign_key_violation THEN NULL; END;
    BEGIN
        PERFORM public.submit_records('kafkaesque','occurrences',jsonb_build_array(v_base || '{"testimony":"Bad score","ka_score":11}'));
        RAISE EXCEPTION 'Invalid score unexpectedly succeeded';
    EXCEPTION WHEN check_violation THEN NULL; END;
    BEGIN
        PERFORM public.submit_records('kafkaesque','occurrences',jsonb_build_array(v_base || '{"submitted_by":"00000000-0000-4000-8000-000000000001"}'));
        RAISE EXCEPTION 'Submitter spoof unexpectedly succeeded';
    EXCEPTION WHEN invalid_parameter_value THEN NULL; END;
    BEGIN
        PERFORM public.submit_records('kafkaesque','subjects','[{"name":"Unauthorized"}]');
        RAISE EXCEPTION 'Contributor inserted reference';
    EXCEPTION WHEN insufficient_privilege THEN NULL; END;
    BEGIN
        PERFORM public.submit_records('private','study_members','[{}]');
        RAISE EXCEPTION 'Private target accepted';
    EXCEPTION WHEN insufficient_privilege THEN NULL; END;
    BEGIN
        INSERT INTO kafkaesque.subjects(name) VALUES ('Direct insert');
        RAISE EXCEPTION 'Direct insert accepted';
    EXCEPTION WHEN insufficient_privilege THEN NULL; END;
    BEGIN
        PERFORM public.submit_records('kafkaesque','presences','[{"subject":"Subject A","start":"2026-12-11 09:00:00","end":null},{"subject":"Subject A","start":"2026-12-10 10:00:00","end":"2026-12-10 11:00:00"}]');
        RAISE EXCEPTION 'Overlap unexpectedly succeeded';
    EXCEPTION WHEN exclusion_violation THEN NULL; END;
    IF (SELECT count(*) FROM kafkaesque.occurrences) <> 1 OR (SELECT count(*) FROM kafkaesque.presences) <> 1 THEN RAISE EXCEPTION 'Atomic rollback failed'; END IF;
    PERFORM public.submit_records('kafkaesque','occurrences',jsonb_build_array(v_base || '{"testimony":"Different testimony"}'));
    UPDATE kafkaesque.occurrences SET testimony='Corrected' WHERE testimony='First';
    IF NOT FOUND THEN RAISE EXCEPTION 'Own update denied'; END IF;
    DELETE FROM kafkaesque.occurrences WHERE testimony='Different testimony';
    IF NOT FOUND THEN RAISE EXCEPTION 'Own delete denied'; END IF;
END $$;
RESET ROLE;
UPDATE private.login_identities SET user_id='00000000-0000-4000-8000-000000000005' WHERE username=session_user;
SET LOCAL ROLE authenticated;
DO $$ BEGIN
    IF (SELECT count(*) FROM kafkaesque.occurrences_v) <> 1 THEN RAISE EXCEPTION 'Contributor cannot read all'; END IF;
    UPDATE kafkaesque.occurrences SET testimony='Wrong' WHERE testimony='Corrected';
    IF FOUND THEN RAISE EXCEPTION 'Updated another contributor record'; END IF;
    DELETE FROM kafkaesque.occurrences WHERE testimony='Corrected';
    IF FOUND THEN RAISE EXCEPTION 'Deleted another contributor record'; END IF;
    UPDATE kafkaesque.presences SET "end"='2026-12-10 18:00:00';
    IF NOT FOUND THEN RAISE EXCEPTION 'Shared update denied'; END IF;
    DELETE FROM kafkaesque.presences;
    IF NOT FOUND THEN RAISE EXCEPTION 'Shared delete denied'; END IF;
END $$;
RESET ROLE;
UPDATE private.login_identities SET user_id='00000000-0000-4000-8000-000000000003' WHERE username=session_user;
SET LOCAL ROLE authenticated;
DO $$ BEGIN
    IF (SELECT count(*) FROM kafkaesque.occurrences_v) <> 1 THEN RAISE EXCEPTION 'Reader cannot read'; END IF;
    UPDATE kafkaesque.occurrences SET testimony='Wrong';
    IF FOUND THEN RAISE EXCEPTION 'Reader update accepted'; END IF;
    BEGIN
        PERFORM public.submit_records('kafkaesque','presences','[{}]');
        RAISE EXCEPTION 'Reader insert accepted';
    EXCEPTION WHEN insufficient_privilege THEN NULL; END;
END $$;
RESET ROLE;
UPDATE private.login_identities SET user_id='00000000-0000-4000-8000-000000000004' WHERE username=session_user;
SET LOCAL ROLE authenticated;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM kafkaesque.occurrences_v) THEN RAISE EXCEPTION 'Cross-study read leak'; END IF;
    IF EXISTS (SELECT 1 FROM public.list_studies()) THEN RAISE EXCEPTION 'Study discovery leak'; END IF;
END $$;
RESET ROLE;
ROLLBACK;
SELECT 'Kafkaesque smoke tests passed' AS result;
