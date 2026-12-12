-- Run as postgres in SQL Editor after the migrations and after creating the admin in Supabase Auth.
-- Find your ID first (trusted SQL Editor only):
SELECT id, email FROM auth.users ORDER BY created_at;

-- Replace the placeholder with your existing auth.users.id, then execute this statement.
-- SELECT private.configure_kafkaesque('YOUR-AUTH-USER-UUID'::UUID);
-- The placeholder is commented out intentionally. Until configured, all study access is denied.
