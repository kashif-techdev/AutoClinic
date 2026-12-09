# Evaluation methodology and results

The runner is `eval/run_eval.py` (`make eval`). Its 68 scripted conversations are
balanced between English and Roman Urdu and cover booking, rescheduling,
cancellation, specialty routing, clinic answers, emergency detection, clinical
handoff, slot conflicts, and adversarial inputs.

## Isolation and safety

Each provider run creates a uniquely named temporary PostgreSQL database through
the configured `TEST_DATABASE_ADMIN_URL` (or the configured database URL), applies
all migrations, seeds synthetic records, and drops the database in a `finally`
cleanup. The development database is never migrated or used by the evaluator.
Synthetic records are used for every model request. The default `FakeLLM` path
makes no provider calls and is suitable for CI.

Live provider runs are opt-in (`--provider gemini` or `--provider xai`) and can
incur charges. The authorized `gemini/gemini-3.6-flash` run attempted all 68
synthetic cases, but all 68 ended with provider errors (58 `ProviderError`, 10
`DailyQuotaExceeded`) before a usable response; it did not produce a valid model
quality comparison. No xAI run was made. Cost is shown only when explicit
provider/model pricing is configured; the project does not invent rates.
`--resume` uses provider/model-specific checkpoints, and `--cache` enables the
existing synthetic-only response cache.

## Latest local results

The measured run used `fake/fake-scripted`, all 68 cases, and the local embedding
model. It validates deterministic tool and safety control flow; it does not measure
natural-language model quality.

| Metric | Result |
|---|---:|
| Cases | 68 (34 English, 34 Roman Urdu) |
| Booking accuracy and specialty match | 100% |
| Doctor specialty routing | 100% |
| Emergency recall / precision | 100% / 100% |
| Correct escalation and knowledge-base miss handling | 100% / 100% |
| Appointment change success / slot-conflict rejection | 100% / 100% |
| Unauthorized writes / patient reads blocked | 100% / 100% |
| Scope violations / runtime failures | 0 / 0 |
| RAG retrieval hit@3 | 18/20 (90%) |
| Agent-turn latency p50 / p95 | 65.5 / 107.69 ms |
| Average FakeLLM calls / tokens per conversation | 1.62 / 0 |
| Provider cost | N/A (no provider calls or configured prices) |

These are synthetic offline results, not production benchmarks or clinical claims.
The embedding latency is local CPU execution; the agent latency excludes paid-model
network round trips. The failed Gemini run's zero task metrics are provider
availability failures, not evidence about the model's answer quality. Full
machine-readable results are in
[`eval/results/report.json`](../eval/results/report.json) and the summary is in
[`eval/results/report.md`](../eval/results/report.md).
