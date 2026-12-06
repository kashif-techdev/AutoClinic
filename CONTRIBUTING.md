# Contributing

Thanks for helping improve AutoClinic. Contributions must follow the project
specification and keep all example clinic, patient, appointment, and document data
synthetic.

## Development setup

1. Install Python 3.11 or newer, Docker Compose, and `make`.
2. Copy `.env.example` to `.env` for local services.
3. Run `make install` to install the application and development tools.
4. Run `make up` to start PostgreSQL, Redis, and Mailhog.
5. Run `make test`, `make lint`, and `make typecheck` before submitting changes.

## Pull requests

- Work on a short-lived branch from `main`; do not push directly to `main`.
- Keep changes focused and use Conventional Commit messages.
- Add or update tests for behavior changes and documentation for user-facing changes.
- Never include secrets, real patient data, or private working documents.
- Describe testing, safety impact, and cost impact in the pull request.
