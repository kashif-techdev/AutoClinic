"""Focused tests for tool authorization and agent confirmation parsing."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from app.agent.graph import _confirmation_decision, _has_citation, _route_intent
from app.agent.tools import (
    AgentToolError,
    ConfirmationRequired,
    GetSlotsArgs,
    ToolContext,
    ToolRegistry,
)
from pydantic import ValidationError


def _registry() -> ToolRegistry:
    return ToolRegistry(
        scheduling=object(),
        sessions=object(),
        identity=object(),
    )


def test_confirmation_requires_a_clear_exact_english_or_roman_urdu_reply() -> None:
    assert _confirmation_decision("Yes!") == "yes"
    assert _confirmation_decision("Haan kar dein.") == "yes"
    assert _confirmation_decision("No, thanks.") == "no"
    assert _confirmation_decision("yes, book it") == "unclear"
    assert _confirmation_decision("not yes") == "unclear"


def test_model_arguments_cannot_authorize_an_appointment_write() -> None:
    registry = _registry()
    context = ToolContext(
        session_id=uuid4(),
        patient_id=uuid4(),
        verified=True,
        confirmed=False,
        language="en",
    )

    with pytest.raises(ConfirmationRequired):
        registry.execute(
            "book_appointment",
            {"slot_id": str(uuid4()), "confirmed": True},
            context,
        )


def test_forged_confirmation_field_is_rejected_even_with_trusted_confirmation() -> None:
    registry = _registry()
    context = ToolContext(
        session_id=uuid4(),
        patient_id=uuid4(),
        verified=True,
        confirmed=True,
        language="en",
    )

    with pytest.raises(ValidationError):
        registry.execute(
            "book_appointment",
            {"slot_id": str(uuid4()), "confirmed": True},
            context,
        )


def test_identity_verification_is_application_only() -> None:
    registry = _registry()

    assert "verify_patient" not in {
        tool["function"]["name"] for tool in registry.model_tools()
    }
    with pytest.raises(AgentToolError, match="initiated by the application"):
        registry.execute(
            "verify_patient",
            {"phone": "15550101234", "dob": "1990-01-01", "otp": "123456"},
            ToolContext(uuid4(), None, False, False, "en"),
        )


def test_slot_queries_require_aware_ascending_time_ranges() -> None:
    doctor_id = uuid4()
    start = datetime.now(UTC)

    with pytest.raises(ValidationError):
        GetSlotsArgs(
            doctor_id=doctor_id,
            start_at=start.replace(tzinfo=None),
            end_at=start + timedelta(hours=1),
        )
    with pytest.raises(ValidationError):
        GetSlotsArgs(
            doctor_id=doctor_id,
            start_at=start + timedelta(hours=1),
            end_at=start,
        )


def test_clinic_answers_require_a_retrieved_source_citation() -> None:
    documents = [{"title": "Clinic Hours"}]

    assert _has_citation("Open on weekdays. [Clinic Hours]", documents)
    assert not _has_citation("Open on weekdays.", documents)
    assert not _has_citation("Open on weekdays. [Other source]", documents)


def test_intent_router_does_not_consume_greetings_with_a_real_question() -> None:
    assert _route_intent("Hi, what are the clinic hours?") == "clinic_info"
    assert _route_intent("Cardiology ke doctor ke sath waqt book kar dein.") == "book"
    assert _route_intent("Clinic ke waqt kya hain?") == "clinic_info"
    assert _route_intent("Dil ke mahir doctor ka pata batayein.") == "find_doctor"
    assert _route_intent("This doctor works at the north clinic.") != "greeting"
    assert _route_intent("Assalam-o-alaikum!") == "greeting"
