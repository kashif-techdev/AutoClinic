# Architecture overview

AutoClinic is a local-first, synthetic-data appointment assistant. The API owns
identity, safety checks, tool authorization, scheduling transactions, and
provider-independent conversation flow. The browser never connects directly to the
database or model providers.

```mermaid
flowchart LR
    Browser["React web client"] -->|HTTP /api| API["FastAPI"]
    API --> Agent["LangGraph conversation agent"]
    Agent --> Safety["Emergency detector and scope guard"]
    Agent --> Tools["Typed, confirmation-gated tools"]
    Tools --> Schedule["Scheduling service"]
    Tools --> RAG["Approved clinic KB"]
    Schedule --> PG[("PostgreSQL")]
    Agent --> Providers["Gemini / xAI adapters or FakeLLM"]
    Agent --> PG
    API --> Redis[("Redis rate limits")]
    PG --> Worker["Celery worker and beat"]
    Worker --> Channels["Console or Mailhog"]
    Staff["Staff dashboard"] -->|staff API + bearer token| API
```

## Request and write flow

1. The web client sends a chat message to the API. Input is masked before storage
   or forwarding to a model.
2. The agent checks for emergencies first, then clinical scope, and routes the
   remaining administrative request to typed tools.
3. A proposed booking, reschedule, or cancellation is summarized and paused for
   explicit user confirmation. The graph supplies trusted authorization after a
   clear affirmative response; model arguments cannot grant it.
4. The scheduling service performs short database transactions. A partial unique
   index on confirmed appointments prevents a second confirmed booking for one slot.
5. Usage metadata, masked audit records, reminders, and handoffs are stored with
   the applicable retention and delete behavior described in the data models.

## Runtime components

- **API:** FastAPI routes, admin authentication, request IDs, CORS, and Redis-backed
  rate limits.
- **Database:** PostgreSQL models and reversible Alembic migrations; test/evaluation
  runs create isolated temporary databases.
- **Agent and models:** LangGraph plus provider adapters. Tests and local evaluation
  default to scripted `FakeLLM`; no database access is granted directly to a model.
- **Knowledge base:** approved Markdown documents are embedded locally and stored
  in Chroma. Unsupported questions are handed to staff rather than answered from
  model memory.
- **Reminders:** Celery worker and beat use Redis as a broker. Console output is the
  default channel; optional local email goes to Mailhog.
- **Web:** React/Vite frontend served by Nginx in Compose; the browser talks only to
  the API.

All published Compose ports bind to loopback. Within the Compose network, services
use their service names and container ports.
