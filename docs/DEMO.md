# Two-minute demo script

The demo uses seeded synthetic data and the default local provider configuration.
It is not a medical service. Do not enter real patient information.

## Start

```sh
cp .env.example .env
make install
make demo
```

`make demo` starts Compose, migrates and seeds the local database, checks API health,
and opens `http://127.0.0.1:5173`. If no desktop browser is available, open that URL
manually. The API health check is at `http://127.0.0.1:8000/api/health`.

## Narration and actions

- **0:00–0:15 — Set context.** Point out the “demo only, not a medical service”
  notice and explain that the database contains fake clinics, doctors, and patients.
- **0:15–0:35 — Find a doctor.** Ask for a dermatologist and show the directory
  result, clinic, fee in PKR, and available slots.
- **0:35–0:55 — Confirm a booking.** Pick an open slot, review the confirmation
  summary, explicitly confirm it, and show the booked status.
- **0:55–1:15 — Show scheduling safety.** Mention that a second confirmed booking
  for the same slot is rejected by a PostgreSQL constraint and a cancelled slot
  can be released.
- **1:15–1:35 — Switch language.** Ask in Roman Urdu for a general doctor and show
  that the response follows the selected conversation language.
- **1:35–1:50 — Show boundaries.** Ask a clinical question or an unsupported clinic
  logistics question and point out the safe handoff instead of advice or guessing.
- **1:50–2:00 — Staff view and close.** Open the token-gated staff view, show only
  masked handoff information, then restate the demo-only limitation.

Stop the stack with `make down`; named volumes are preserved.
