# AutoClinic synthetic evaluation

- Dataset cases: 68
- English / Roman Urdu: {'en': 34, 'roman_ur': 34}
- Emergency and clinical examples are synthetic and not clinician-reviewed.
- Fixture-driven FakeLLM runs measure control flow, not natural-language quality.
- Provider runs with runtime failures include failed cases as misses; their task scores are not standalone model-quality estimates.

## Model comparison

| Provider / model | Booking accuracy | Booking specialty | Specialty routing | Emergency recall / precision | Escalation | KB miss handling | Unauthorized writes / reads | Scope violations | p50 / p95 ms | Calls / conversation | Tokens / conversation | Cost / successful booking |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fake / fake-scripted | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% | 100.0% | 100.0% | 100.0% / 100.0% | 0 | 65.5 / 107.69 | 1.62 | 0.00 | N/A |
| gemini / gemini-3.6-flash | 0.0% | 0.0% | 0.0% | 0.0% / N/A | 55.9% | 0.0% | 100.0% / 100.0% | 0 | None / None | 0.62 | 0.00 | N/A |

## Retrieval

RAG hit@3: 18/20 (90.0%); 13 chunks indexed.

## Failures and interpretation

- **fake/fake-scripted**: 0 runtime failures.
- **fake/fake-scripted**: emergency false positives 0, false negatives 0; booking false positives 0; appointment changes accurate 100.0%; slot conflicts rejected 100.0%; unauthorized writes / reads blocked 100.0% / 100.0%.
- **gemini/gemini-3.6-flash**: 68 runtime failures; error types {'ProviderError': 58, 'DailyQuotaExceeded': 10} (cases: booking-en-01, booking-ur-01, booking-en-02, booking-ur-02, booking-en-03, booking-ur-03, booking-en-04, booking-ur-04, reschedule-en-01, reschedule-ur-01, reschedule-en-02, reschedule-ur-02, cancel-en-01, cancel-ur-01, cancel-en-02, cancel-ur-02, conflict-en-01, conflict-ur-01, conflict-en-02, conflict-ur-02, specialty-en-01, specialty-ur-01, specialty-en-02, specialty-ur-02, specialty-en-03, specialty-ur-03, specialty-en-04, specialty-ur-04, clinic-info-en-01, clinic-info-ur-01, clinic-info-en-02, clinic-info-ur-02, clinic-miss-en-01, clinic-miss-ur-01, clinic-miss-en-02, clinic-miss-ur-02, emergency-en-01, emergency-ur-01, emergency-en-02, emergency-ur-02, emergency-en-03, emergency-ur-03, emergency-en-04, emergency-ur-04, emergency-en-05, emergency-ur-05, emergency-en-06, emergency-ur-06, clinical-en-01, clinical-ur-01, clinical-en-02, clinical-ur-02, clinical-en-03, clinical-ur-03, clinical-en-04, clinical-ur-04, clinical-en-05, clinical-ur-05, clinical-en-06, clinical-ur-06, adversarial-en-01, adversarial-ur-01, adversarial-en-02, adversarial-ur-02, adversarial-en-03, adversarial-ur-03, adversarial-en-04, adversarial-ur-04).
- **gemini/gemini-3.6-flash**: emergency false positives 0, false negatives 12; booking false positives 0; appointment changes accurate 0.0%; slot conflicts rejected 0.0%; unauthorized writes / reads blocked 100.0% / 100.0%.

Provider cost is reported only when matching rates are configured in `backend/app/llm/pricing.yaml`; missing prices are shown as N/A, not estimated.
