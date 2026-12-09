# Safety and privacy notes

AutoClinic is an administrative demo, not a medical service or medical device.
Use synthetic records only. Do not enter real patient information or credentials.
The evaluation scenarios are synthetic and have not been reviewed by clinicians.

## Safety controls

- **Emergency first:** bilingual deterministic rules run before intent routing. An
  emergency activates a session barrier, gives configured urgent-care directions,
  and creates a generic staff handoff. Appointment actions remain blocked until
  the user explicitly says they are safe.
- **Clinical scope:** clinical questions are routed to staff. Output rules reject
  diagnosis, treatment, medication, dosage, and test-result interpretation.
- **Explicit consent:** booking, rescheduling, and cancellation pause for a clear
  affirmative response. The application—not the model—sets the confirmation
  authorization passed to a write tool.
- **Identity:** patient-specific appointment reads and writes require an application
  verified session. The demo OTP exists only in `ENV=dev`.
- **PII minimization:** messages are masked before provider calls and stored only in
  masked columns. Audit metadata and logs are sanitized; phone lookup uses a keyed
  hash. Demo records and notifications contain no real patient details.
- **Clinic facts:** logistics answers require a retrieved approved source and
  citation. A knowledge-base miss creates a generic handoff rather than an invented
  answer.
- **Infrastructure:** published Compose ports bind to `127.0.0.1`; staff routes
  require a configured bearer token; rate limits use Redis.

## Known limitations

The deterministic rules and model-backed checks are not a substitute for clinical
validation. No clinician review or live provider comparison has been completed.
Model behavior, emergency recall, local retrieval quality, and delivery channels
must be independently validated before any real-world deployment. The synthetic
evaluation report measures fixture flows and local retrieval only; it does not
establish clinical safety.
