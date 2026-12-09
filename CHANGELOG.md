# Changelog

All notable changes to AutoClinic are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Bilingual appointment-agent API, React client, safety controls, and staff view.
- PostgreSQL-backed scheduling, idempotent synthetic development seed, and reminders.
- Local RAG retrieval, scripted evaluation runner, and architecture/safety/demo docs.

### Changed
- Completed the local project foundation through evaluation and release polish.
- Prioritize explicit booking and doctor-search intents over clinic-info keywords.

### Fixed
- Detect throat-swelling emergencies and Roman Urdu diagnosis requests in safety rules.
- Use specialty-matched slots when measuring synthetic booking accuracy.

### Evaluation
- 68 balanced synthetic conversations; FakeLLM-only agent checks met all measured
  booking and safety targets, with no runtime failures or scope violations.
- Local RAG hit@3: 18/20 (90%). The authorized Gemini run failed on all cases
  with provider/quota errors; no usable provider-quality result was produced.
