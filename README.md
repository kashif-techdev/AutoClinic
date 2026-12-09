# AutoClinic

AutoClinic is an appointment agent for clinics and other service businesses, with
healthcare as its flagship case study. It supports bilingual clinic discovery,
appointment management, approved-document answers, and staff escalation using
synthetic demo data.

> **Demo only, not a medical service.** AutoClinic is not a doctor and does not provide
> diagnosis, treatment, or medication advice. Use synthetic data only. Emergency or
> clinical concerns require qualified local help.

## Local development

Requirements: Python 3.11+, Node.js 18+, Docker Compose, and `make`.

```sh
cp .env.example .env
make install
make demo
make test
make lint
make typecheck
```

`make up` starts the API at `http://localhost:8000` as well as PostgreSQL, Redis,
Mailhog, the Celery reminder worker and beat scheduler, and the web app at
`http://localhost:5173`. The API health endpoint is available at
`http://localhost:8000/api/health`. For host-based web development, run `npm ci
--prefix web` once and use `make web`; the Vite server proxies API requests to
`localhost:8000`. To run the API from the host instead, stop the Compose API with
`docker compose stop api` before using `make api`.
Optional email delivery uses Mailhog.
PostgreSQL is published on host
port `5433` by default; set `POSTGRES_PORT` to override it. Connect from the host at
`localhost:5433` by default, or `localhost:<POSTGRES_PORT>` when overridden. If you
set `DATABASE_URL` explicitly, keep its host port in sync. Containers in the Compose
network should use `postgres:5432`. All published Compose services bind to
`127.0.0.1` only, so they are not exposed on other network interfaces.

`make up` also starts the Celery reminder worker and beat scheduler. Reminders are
created at T−24h and T−2h, and pending reminders are updated on reschedule or cancelled
on appointment cancellation. Console delivery is the default. Set
`REMINDER_CHANNEL=email` to send synthetic, patient-independent messages through
Mailhog to `REMINDER_EMAIL_TO`; no patient email or phone is stored for delivery.
An immediate booking confirmation is attempted after the booking commits; delivery
failure is reported separately and does not undo or misreport the confirmed booking.
`make worker` and `make beat` run the processes directly from the host.

`make demo` builds and starts the Compose stack, applies migrations, loads the
idempotent synthetic clinics, doctors, slots, and patients, checks API health,
and opens the web UI. To start services without opening the demo, use `make up`;
`make seed` applies migrations before loading synthetic data.
Stop the local services with `make down`. This preserves the local database volume.
Seeding is restricted to `ENV=dev`; a non-development environment must set
`PHONE_HASH_KEY` to a private key before application settings load.
The public API provides chat, identity verification, clinic and doctor catalogs, and
available slots. Configure `CORS_ORIGINS` for the frontend origin. Staff endpoints
require an `ADMIN_TOKEN` bearer token; leave it unset to keep staff access disabled.
Chat and verification requests have Redis-backed per-client rate limits, and responses
carry an `X-Request-ID` for support. The dev OTP is `123456`; it must not be enabled
outside a synthetic local environment.
The clinic knowledge base uses Chroma and the local multilingual
[`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
embedding model. The model files are downloaded on first use; embedding and
retrieval run locally on CPU. Run `make rag-ingest` after changing approved
documents. Run `make rag-eval` to measure hit@3 on the 20 bilingual retrieval
queries. The persistent index is stored under `.cache/chroma` by default;
configure `RAG_PERSIST_DIR`,
`RAG_SIMILARITY_THRESHOLD`, and `RAG_TOP_K` to adjust local retrieval.
Answers about clinic logistics must cite an approved document. Parking and
payment details are not published in the synthetic KB, so those questions are
handed to clinic staff instead of guessed.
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

## Language model configuration

The backend has provider-neutral clients for Gemini and xAI, plus a scripted
`FakeLLM` for tests. Configure the fast and main roles independently with
`LLM_PROVIDER_FAST`/`LLM_MODEL_FAST` and `LLM_PROVIDER_MAIN`/`LLM_MODEL_MAIN`;
only the matching provider API key is needed. An optional second provider/model can
be set with `LLM_FALLBACK_PROVIDER` and `LLM_FALLBACK_MODEL`; fallback is disabled
for evaluation runs. Provider model IDs in `.env.example`
were checked against official provider documentation on 2026-12-06.

Set `LLM_CACHE=1` only for synthetic `dev` or `eval` data. Cache files are
restricted to the local user and contain model responses; prompts are not written
to the cache or usage table. Requests are limited per provider/model and transient
provider errors use bounded retry with jitter. Daily quota exhaustion is not
retried. `backend/app/llm/pricing.yaml` is intentionally empty: add prices from
the provider console before cost estimates are emitted. It uses JSON-compatible
YAML with `models` keyed as `provider/model`, each containing decimal-string
`input_usd_per_million` and `output_usd_per_million` rates. No real provider
requests are made by the test suite.

## Evaluation

Run `make eval` for the 68-case synthetic English/Roman Urdu suite. The default
uses the scripted `FakeLLM` and the local retrieval model; it does not call a
paid provider. The runner migrates and seeds a uniquely named temporary database
on the local PostgreSQL service, then drops it. It never uses the development
database. Install the `rag` extra (`make install`) before running with retrieval
evaluation enabled. `--skip-rag` runs the agent metrics without loading embeddings.

```sh
python eval/run_eval.py --provider fake --skip-rag
python eval/run_eval.py --provider fake --limit 8 --skip-rag
python eval/run_eval.py --provider gemini --model MODEL_ID --resume --cache
python eval/run_eval.py --provider gemini --model MODEL_ID \
  --compare-with xai:MODEL_ID --resume
```

The report and resumable provider/model checkpoints are written under
`eval/results/`; checkpoints are local-only. Reports include safety, booking,
specialty-routing, escalation, latency, usage, and cost metrics by language and
provider/model. Provider requests only happen when a real provider is explicitly
selected and its API key is configured. Live comparisons can incur provider
charges. Cost remains `N/A` until explicit per-model rates are entered in
`backend/app/llm/pricing.yaml`. FakeLLM results validate deterministic safety
and tool-control flows, not a model's natural-language quality. All conversation
cases are synthetic and have not been clinician-reviewed.

The current offline evaluation measured FakeLLM booking accuracy, specialty
selection, emergency recall and precision, escalation, and unauthorized access at
100%; scope violations were 0. Local RAG hit@3 was 18/20 (90%). See
[the detailed evaluation report](./eval/results/report.md) and
[evaluation notes](./docs/EVALUATION.md). These are deterministic fixture and
retrieval results, not provider-model quality claims. No live Gemini/xAI
comparison completed. An authorized Gemini run attempted all 68 synthetic cases
but every case ended in a provider/quota error before a usable response; its task
scores are operational failures, not a model-quality result. No xAI run was made.
See the report for the error counts; cost is unavailable because pricing is not
configured.

## Safety and privacy

All project data and examples must be synthetic. Never submit real patient data or
credentials. This portfolio project is administrative software, not a medical device or
medical service. See [the safety notes](./docs/SAFETY.md) and [SECURITY.md](./SECURITY.md)
for reporting security issues.

## Architecture

See [the architecture overview](./docs/ARCHITECTURE.md) for the application flow,
database boundaries, and background reminder components. A short local demo script
is available in [docs/DEMO.md](./docs/DEMO.md).

## Project status

See [CHANGELOG.md](./CHANGELOG.md) for the project change history and release notes.
