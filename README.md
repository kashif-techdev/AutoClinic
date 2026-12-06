# AutoClinic

AutoClinic is an appointment agent for clinics and other service businesses, with
healthcare as its flagship case study. The project is being built phase by phase; the
current foundation exposes a health endpoint and local development services.

> **Demo only, not a medical service.** AutoClinic is not a doctor and does not provide
> diagnosis, treatment, or medication advice. Use synthetic data only. Emergency or
> clinical concerns require qualified local help.

## Local development

Requirements: Python 3.11+, Docker Compose, and `make`.

```sh
cp .env.example .env
make install
make up
make test
make lint
make typecheck
make api
```

The API health endpoint is available at `http://localhost:8000/api/health`. PostgreSQL,
Redis, and Mailhog are provided for local development. The core database migration uses
PostgreSQL; the API does not yet use Redis or Mailhog. PostgreSQL is published on host
port `5433` by default; set `POSTGRES_PORT` to override it. Connect from the host at
`localhost:5433` by default, or `localhost:<POSTGRES_PORT>` when overridden. If you
set `DATABASE_URL` explicitly, keep its host port in sync. Containers in the Compose
network should use `postgres:5432`. All published Compose services bind to
`127.0.0.1` only, so they are not exposed on other network interfaces.

Stop the local services with `make down`. This preserves the local database volume.
After installing dependencies and starting Compose, apply the database schema with
`alembic upgrade head` from the repository root.
Run `make seed` to load the idempotent synthetic clinics, doctors, slots, and patients.
Seeding is restricted to `ENV=dev`; a non-development environment must set
`PHONE_HASH_KEY` to a private key before application settings load.
The development identity-verification demo code is `123456`; it is unavailable
outside `ENV=dev`. Emergency numbers are configurable with
`EMERGENCY_NUMBERS_JSON` (for example, `{"pk":"1122"}`).
The backend tests include PostgreSQL integration cases and create/drop isolated
`autoclinic_test_<id>` databases through the local `postgres` maintenance database;
they never migrate or modify the `autoclinic` development database. Set
`TEST_DATABASE_ADMIN_URL` if the local Compose credentials or port differ from the
defaults.
Messages are deleted with their session and reminders with their appointment;
handoffs, audit entries, and LLM usage records are retained with a null session
reference. Session records are retained if their patient is deleted.

## Safety and privacy

All project data and examples must be synthetic. Never submit real patient data or
credentials. This portfolio project is administrative software, not a medical device or
medical service. See [SECURITY.md](./SECURITY.md) for reporting security issues.

## Project status

See [CHANGELOG.md](./CHANGELOG.md) for changes. Development follows focused,
issue-linked pull requests, with each build phase reviewed before the next begins.
