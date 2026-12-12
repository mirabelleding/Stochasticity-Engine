# Supabase

The project utilizes **Supabase PostgreSQL** as a multi-study research database, providing a shared infrastructure for data collection, persistence, authentication and access control.

Each study is represented as an independent PostgreSQL schema, allowing its data structures, relationships, constraints and views to be defined independently while reusing the platform's authorization and submission mechanisms.

## Database Architecture

| Schema | Responsibility |
|---|---|
| `private` | Study registration, membership, table configuration, identity management and authorization |
| `public` | Generalized RPC interfaces for study discovery, membership management and data submission |
| `auth` | User authentication and identity management, maintained by Supabase |
| Study-specific schemas | "Research" data, relational structures, constraints and views |

Study-specific schemas are registered through the platform infrastructure. The application layer remains independent of individual study definitions.

## Access Control

Authorization is governed by three dimensions: study-level roles, table-level access modes and record-level ownership.

### Study Roles

Roles are defined at the study (schema) level rather than the database
level. A user may hold different roles across multiple studies.

| Role | Description |
|---|---|
| `admin` | Full access to study data and membership management |
| `contributor` | Read and write access according to table-level access modes |
| `reader` | Read-only access to study data |

### Table Access Modes

Each registered table defines an access mode governing contributor write permissions.

| Access Mode | Contributor Permissions |
|---|---|
| `restricted` | Read only |
| `unrestricted` | Insert, update and delete any record |
| `ownership_based` | Insert records; update and delete individually submitted records only |

Administrators retain full data access across all three modes. Authorization is enforced at the database level through PostgreSQL row-level security and column-level privileges.

### Authentication

The platform supports two authentication mechanisms:

- **Supabase Auth** for application and API access.
- **Individual PostgreSQL logins** for direct database access.

Both mechanisms resolve to the same user identity and study-level permissions.

## Data Submission

The generalized PostgreSQL function `public.submit_records()` provides a unified submission interface across registered study schemas and tables.

The submission mechanism performs:

- Study-level and table-level authorization.
- Writable-column validation.
- Foreign key resolution through PostgreSQL catalogue introspection.
- Automatic assignment of submission metadata where applicable.
- Atomic batch insertion.

Invalid records, unresolved references and constraint violations result in rejection of the entire submission.

Study-specific validation is maintained through native PostgreSQL constraints, generated columns, indexes and triggers where applicable.

## Database Management

Database definitions are maintained through versioned SQL migrations in `migrations/`, managed using the Supabase CLI.

Migrations distinguish shared platform infrastructure from study-specific implementations.

Study provisioning is performed separately from schema migration, registering the study, assigning its initial administrator and configuring table-level permissions.

*For local database initialization and integration testing, see [Testing](../docs/testing.md).*