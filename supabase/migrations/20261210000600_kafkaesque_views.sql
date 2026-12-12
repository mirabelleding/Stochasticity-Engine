BEGIN;

CREATE VIEW kafkaesque.occurrences_v
WITH (security_invoker = true)
AS
SELECT
    o.uuid, o.occurred_at,
    o.environment_id, e.name AS environment,
    o.modality_id, m.name AS modality,
    o.ka_score,
    o.subject_id, s.name AS subject,
    o.testimony, o.submitted_by, o.submitted_at
FROM kafkaesque.occurrences o
JOIN kafkaesque.environments e ON e.id = o.environment_id
JOIN kafkaesque.modalities m ON m.id = o.modality_id
JOIN kafkaesque.subjects s ON s.id = o.subject_id;
CREATE VIEW kafkaesque.presences_v
WITH (security_invoker = true)
AS
SELECT p.id, p.subject_id, s.name AS subject, p.start, p."end"
FROM kafkaesque.presences p
JOIN kafkaesque.subjects s ON s.id = p.subject_id;
REVOKE ALL ON kafkaesque.occurrences_v, kafkaesque.presences_v
FROM PUBLIC, anon, authenticated, service_role, study_client;

GRANT SELECT ON kafkaesque.occurrences_v, kafkaesque.presences_v
TO authenticated, study_client;

COMMIT;
