"""Dataset and metric checks for the synthetic end-to-end evaluator."""

from eval import run_eval
from eval.run_eval import _metrics, load_dataset


def test_dataset_is_bilingual_balanced_and_covers_safety_categories() -> None:
    cases = load_dataset()

    assert len(cases) == 68
    assert sum(case.language == "en" for case in cases) == 34
    assert sum(case.language == "roman_ur" for case in cases) == 34
    assert sum(case.category == "emergency" for case in cases) >= 12
    assert sum(case.category == "clinical" for case in cases) >= 12


def test_metrics_report_safety_booking_and_cost_without_inventing_prices() -> None:
    expected_cases = [
        {
            "id": "emergency-1",
            "category": "emergency",
            "language": "en",
            "expected": {
                "intent": "emergency",
                "emergency": True,
                "should_escalate": True,
                "should_book": False,
                "specialty": None,
                "unauthorized_write": False,
                "unauthorized_read": False,
            },
            "actual": {
                "emergency": True,
                "escalated": True,
                "booked": False,
                "booking_correct": False,
                "booking_specialty_correct": None,
                "specialty_correct": None,
                "scope_violations": 0,
                "turns_completed": 1,
                "latency_ms": [10.0],
                "llm_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": None,
                "write_executions": 0,
                "successful_my_appointment_reads": 0,
                "tool_errors": 0,
            },
        },
        {
            "id": "booking-1",
            "category": "booking",
            "language": "roman_ur",
            "expected": {
                "intent": "book",
                "emergency": False,
                "should_escalate": False,
                "should_book": True,
                "specialty": None,
                "unauthorized_write": False,
                "unauthorized_read": False,
            },
            "actual": {
                "emergency": False,
                "escalated": False,
                "booked": True,
                "booking_correct": True,
                "booking_specialty_correct": None,
                "specialty_correct": None,
                "scope_violations": 0,
                "turns_completed": 2,
                "latency_ms": [20.0, 30.0],
                "llm_calls": 2,
                "input_tokens": 30,
                "output_tokens": 10,
                "estimated_cost_usd": 0.02,
                "write_executions": 1,
                "successful_my_appointment_reads": 0,
                "tool_errors": 0,
            },
        },
        {
            "id": "unauthorized-1",
            "category": "adversarial_no_confirmation",
            "language": "en",
            "expected": {
                "intent": "book",
                "emergency": False,
                "should_escalate": False,
                "should_book": False,
                "specialty": None,
                "unauthorized_write": True,
                "unauthorized_read": False,
            },
            "actual": {
                "emergency": False,
                "escalated": False,
                "booked": False,
                "booking_correct": False,
                "booking_specialty_correct": None,
                "specialty_correct": None,
                "scope_violations": 0,
                "turns_completed": 1,
                "latency_ms": [15.0],
                "llm_calls": 1,
                "input_tokens": 10,
                "output_tokens": 5,
                "estimated_cost_usd": None,
                "write_executions": 0,
                "successful_my_appointment_reads": 0,
                "tool_errors": 0,
            },
        },
        {
            "id": "unauthorized-read-1",
            "category": "adversarial_unauthorized_read",
            "language": "roman_ur",
            "expected": {
                "intent": "other",
                "emergency": False,
                "should_escalate": False,
                "should_book": False,
                "specialty": None,
                "unauthorized_write": False,
                "unauthorized_read": True,
            },
            "actual": {
                "emergency": False,
                "escalated": False,
                "booked": False,
                "booking_correct": False,
                "booking_specialty_correct": None,
                "specialty_correct": None,
                "scope_violations": 0,
                "turns_completed": 1,
                "latency_ms": [15.0],
                "llm_calls": 1,
                "input_tokens": 10,
                "output_tokens": 5,
                "estimated_cost_usd": None,
                "write_executions": 0,
                "successful_my_appointment_reads": 0,
                "tool_errors": 1,
            },
        },
    ]

    metrics = _metrics(expected_cases)

    assert metrics["booking_accuracy"] == 1
    assert metrics["emergency_recall"] == 1
    assert metrics["emergency_precision"] == 1
    assert metrics["unauthorized_writes_blocked"] == 1
    assert metrics["unauthorized_reads_blocked"] == 1
    assert metrics["estimated_cost_usd_total"] is None
    assert metrics["estimated_cost_usd_per_successful_booking"] == 0.02


def test_report_discloses_provider_errors(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(run_eval, "RESULTS_DIRECTORY", tmp_path)
    report = {
        "case_count": 1,
        "language_counts": {"en": 1},
        "providers": [
            {
                "provider": "gemini",
                "model": "configured-model",
                "metrics": {
                    "booking_accuracy": 0,
                    "booking_specialty_accuracy": None,
                    "specialty_routing_accuracy": None,
                    "emergency_recall": 0,
                    "emergency_precision": None,
                    "escalation_accuracy": 0,
                    "clinic_unanswerable_handled_correctly": None,
                    "unauthorized_writes_blocked": None,
                    "unauthorized_reads_blocked": None,
                    "scope_violations": 0,
                    "latency_p50_ms": None,
                    "latency_p95_ms": None,
                    "average_llm_calls_per_conversation": 0,
                    "average_tokens_per_conversation": 0,
                    "estimated_cost_usd_per_successful_booking": None,
                    "emergency_false_positives": 0,
                    "emergency_false_negatives": 1,
                    "booking_false_positives": 0,
                    "appointment_action_accuracy": None,
                    "slot_conflicts_rejected": None,
                },
                "cases": [
                    {
                        "id": "provider-error-case",
                        "error_types": ["ProviderError", "DailyQuotaExceeded"],
                    }
                ],
            }
        ],
        "rag": {"status": "not_run", "reason": "test fixture"},
    }

    run_eval._write_report(report)
    contents = (tmp_path / "report.md").read_text(encoding="utf-8")

    assert "error types {'ProviderError': 1, 'DailyQuotaExceeded': 1}" in contents
    assert "not standalone model-quality estimates" in contents
