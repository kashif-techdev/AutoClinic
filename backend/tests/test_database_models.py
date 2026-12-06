"""Tests for core SQLAlchemy model metadata."""

from app.db.models import (
    Appointment,
    AppointmentStatus,
    AuditLog,
    Base,
    Handoff,
    HandoffReason,
    HandoffStatus,
    LLMCall,
    Message,
    SlotStatus,
)


def test_core_models_register_expected_tables() -> None:
    assert set(Base.metadata.tables) == {
        "clinics",
        "specialties",
        "doctors",
        "slots",
        "patients",
        "appointments",
        "sessions",
        "messages",
        "handoffs",
        "reminders",
        "audit_logs",
        "llm_calls",
    }


def test_confirmed_appointment_index_is_partial_and_unique() -> None:
    index = next(
        index
        for index in Appointment.__table__.indexes
        if index.name == "uq_appointments_confirmed_slot"
    )

    assert index.unique
    assert str(index.dialect_options["postgresql"]["where"]) == "status = 'confirmed'"


def test_database_enum_values_match_schema_contract() -> None:
    assert [status.value for status in SlotStatus] == [
        "open",
        "held",
        "booked",
        "blocked",
    ]
    assert [status.value for status in AppointmentStatus] == [
        "confirmed",
        "cancelled",
        "completed",
        "no_show",
    ]
    assert [reason.value for reason in HandoffReason] == [
        "emergency",
        "clinical",
        "ambiguous",
        "user_request",
        "kb_miss",
    ]
    assert [status.value for status in HandoffStatus] == ["open", "resolved"]


def test_persisted_message_and_audit_content_is_explicitly_masked() -> None:
    assert "content_masked" in Message.__table__.c
    assert "content" not in Message.__table__.c
    assert "summary_masked" in Handoff.__table__.c
    assert "metadata_json_masked" in AuditLog.__table__.c
    assert "metadata_json" not in AuditLog.__table__.c
    assert "error_code" in LLMCall.__table__.c
    assert "error" not in LLMCall.__table__.c
