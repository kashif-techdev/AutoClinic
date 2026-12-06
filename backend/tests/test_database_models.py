"""Tests for core SQLAlchemy model metadata."""

from app.db.models import (
    Appointment,
    AppointmentStatus,
    Base,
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
