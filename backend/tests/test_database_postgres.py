"""PostgreSQL integration tests for core migrations and constraints."""

import hashlib
import hmac
import os
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from app.config import settings
from app.db.models import (
    Appointment,
    AppointmentStatus,
    AuditLog,
    Base,
    Clinic,
    ConversationSession,
    Doctor,
    Handoff,
    HandoffReason,
    LLMCall,
    Message,
    Patient,
    Reminder,
    Slot,
    SlotStatus,
    Specialty,
)
from app.db.seed import seed_database
from sqlalchemy import create_engine, func, inspect, make_url, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[2]
CORE_TABLES = {
    "clinics",
    "specialties",
    "doctors",
    "slots",
    "patients",
    "appointments",
}
SUPPORTING_TABLES = {
    "sessions",
    "messages",
    "handoffs",
    "reminders",
    "audit_logs",
    "llm_calls",
}
ALL_TABLES = CORE_TABLES | SUPPORTING_TABLES


@dataclass(frozen=True)
class SeededRecords:
    clinic_id: UUID
    specialty_id: UUID
    doctor_id: UUID
    patient_id: UUID
    slot_id: UUID
    slot_start: datetime
    patient_phone_hash: str
    patient_dob: date


@pytest.fixture
def migrated_database() -> Iterator[tuple[Engine, Config]]:
    configured_url = os.getenv("TEST_DATABASE_ADMIN_URL", settings.database_url)
    admin_url = make_url(configured_url).set(host="127.0.0.1", database="postgres")
    database_name = f"autoclinic_test_{uuid4().hex}"
    if database_name == make_url(settings.database_url).database:
        raise RuntimeError(
            "Refusing to use the application database for integration tests"
        )

    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    test_engine: Engine | None = None
    database_created = False
    try:
        with admin_engine.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{database_name}"'))
        database_created = True

        test_url = admin_url.set(database=database_name)
        test_engine = create_engine(test_url, pool_pre_ping=True)
        config = Config(str(ROOT / "alembic.ini"))
        config.attributes["database_url"] = test_url.render_as_string(
            hide_password=False
        )
        command.upgrade(config, "head")
        yield test_engine, config
    finally:
        if test_engine is not None:
            test_engine.dispose()
        if database_created:
            with admin_engine.connect() as connection:
                connection.execute(
                    text(f'DROP DATABASE "{database_name}" WITH (FORCE)')
                )
        admin_engine.dispose()


def create_prerequisites(engine: Engine) -> SeededRecords:
    with Session(engine) as session:
        clinic = Clinic(
            name="Synthetic Test Clinic",
            address="1 Test Road",
            city="Test City",
            phone="0000000000",
            hours_json={},
            timezone="UTC",
        )
        specialty = Specialty(name="General", keywords=["general"])
        session.add_all([clinic, specialty])
        session.flush()

        doctor = Doctor(
            name="Synthetic Test Doctor",
            specialty_id=specialty.id,
            clinic_id=clinic.id,
            fee_pkr=1000,
            languages=["en"],
        )
        patient = Patient(
            full_name="Synthetic Test Patient",
            phone_hash=uuid4().hex,
            phone_last4="0000",
            dob=date(1990, 1, 1),
        )
        session.add_all([doctor, patient])
        session.flush()

        start_at = datetime.now(UTC) + timedelta(days=1)
        slot = Slot(
            doctor_id=doctor.id,
            start_at=start_at,
            end_at=start_at + timedelta(minutes=30),
        )
        session.add(slot)
        session.flush()
        records = SeededRecords(
            clinic_id=clinic.id,
            specialty_id=specialty.id,
            doctor_id=doctor.id,
            patient_id=patient.id,
            slot_id=slot.id,
            slot_start=start_at,
            patient_phone_hash=patient.phone_hash,
            patient_dob=patient.dob,
        )
        session.commit()
        return records


def table_counts(engine: Engine) -> dict[str, int]:
    tables = (Clinic, Specialty, Doctor, Slot, Patient, Appointment)
    with Session(engine) as session:
        counts = {}
        for model in tables:
            count = session.scalar(select(func.count()).select_from(model.__table__))
            assert count is not None
            counts[model.__tablename__] = count
        return counts


def run_make_seed(database_url: str, phone_hash_key: str) -> None:
    environment = os.environ.copy()
    environment["PATH"] = os.pathsep.join(
        [str(ROOT / ".venv" / "bin"), environment.get("PATH", "")]
    )
    environment.update(
        ENV="dev",
        DATABASE_URL=database_url,
        PHONE_HASH_KEY=phone_hash_key,
    )
    subprocess.run(["make", "seed"], cwd=ROOT, env=environment, check=True)


def assert_constraint_rejected(
    engine: Engine, record: object, constraint_name: str
) -> None:
    with pytest.raises(IntegrityError) as error:
        with Session(engine) as session:
            session.add(record)
            session.commit()

    assert error.value.orig.diag.constraint_name == constraint_name


def test_fresh_database_migrates_up_down_and_up_again(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, config = migrated_database

    command.downgrade(config, "base")
    assert not (set(inspect(engine).get_table_names()) & ALL_TABLES)

    command.upgrade(config, "head")
    assert ALL_TABLES <= set(inspect(engine).get_table_names())


def test_migrated_schema_matches_model_metadata(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database

    with engine.connect() as connection:
        migration_context = MigrationContext.configure(connection)
        differences = compare_metadata(migration_context, Base.metadata)

    assert differences == []


def test_confirmed_appointments_prevent_double_booking_but_cancellation_frees_slot(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)

    first = Appointment(patient_id=records.patient_id, slot_id=records.slot_id)
    with Session(engine) as session:
        session.add(first)
        session.flush()
        first_id = first.id
        session.commit()

    assert_constraint_rejected(
        engine,
        Appointment(patient_id=records.patient_id, slot_id=records.slot_id),
        "uq_appointments_confirmed_slot",
    )

    cancelled = Appointment(
        patient_id=records.patient_id,
        slot_id=records.slot_id,
        status=AppointmentStatus.CANCELLED,
    )
    with Session(engine) as session:
        session.add(cancelled)
        session.commit()

    with Session(engine) as session:
        saved_first = session.get(Appointment, first_id)
        assert saved_first is not None
        saved_first.status = AppointmentStatus.CANCELLED
        session.add(Appointment(patient_id=records.patient_id, slot_id=records.slot_id))
        session.commit()

    with Session(engine) as session:
        confirmed = session.query(Appointment).filter_by(
            slot_id=records.slot_id, status=AppointmentStatus.CONFIRMED
        )
        assert confirmed.count() == 1


def test_slot_start_time_is_unique_per_doctor(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)

    assert_constraint_rejected(
        engine,
        Slot(
            doctor_id=records.doctor_id,
            start_at=records.slot_start,
            end_at=records.slot_start + timedelta(minutes=60),
        ),
        "uq_slots_doctor_start_at",
    )


def test_slot_end_must_be_after_start(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    start_at = records.slot_start + timedelta(hours=1)

    assert_constraint_rejected(
        engine,
        Slot(
            doctor_id=records.doctor_id,
            start_at=start_at,
            end_at=start_at,
        ),
        "ck_slots_end_after_start",
    )


def test_doctor_fee_must_be_non_negative(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)

    assert_constraint_rejected(
        engine,
        Doctor(
            name="Invalid Fee Doctor",
            specialty_id=records.specialty_id,
            clinic_id=records.clinic_id,
            fee_pkr=-1,
            languages=["en"],
        ),
        "ck_doctors_fee_pkr_nonnegative",
    )


def test_patient_phone_hash_is_unique(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)

    assert_constraint_rejected(
        engine,
        Patient(
            full_name="Duplicate Hash Patient",
            phone_hash=records.patient_phone_hash,
            phone_last4="1111",
            dob=records.patient_dob,
        ),
        "uq_patients_phone_hash",
    )


def test_session_and_appointment_deletes_apply_retention_rules(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    expires_at = datetime.now(UTC) + timedelta(days=1)

    with Session(engine) as session:
        conversation = ConversationSession(
            patient_id=records.patient_id, language="en", expires_at=expires_at
        )
        appointment = Appointment(
            patient_id=records.patient_id, slot_id=records.slot_id
        )
        session.add_all([conversation, appointment])
        session.flush()

        message = Message(
            session_id=conversation.id, role="user", content_masked="[MASKED]"
        )
        handoff = Handoff(
            session_id=conversation.id,
            reason=HandoffReason.AMBIGUOUS,
            summary_masked="[MASKED]",
        )
        audit_log = AuditLog(
            session_id=conversation.id,
            actor="system",
            action="test",
            entity="session",
            metadata_json_masked={"content": "[MASKED]"},
        )
        llm_call = LLMCall(
            session_id=conversation.id,
            role="fast",
            provider="test",
            model="synthetic",
            input_tokens=1,
            output_tokens=1,
            latency_ms=1,
            error_code=None,
        )
        reminder = Reminder(
            appointment_id=appointment.id,
            send_at=expires_at,
            channel="email",
            payload_json={"content": "[MASKED]"},
        )
        session.add_all([message, handoff, audit_log, llm_call, reminder])
        session.flush()
        ids = (
            conversation.id,
            appointment.id,
            message.id,
            handoff.id,
            audit_log.id,
            llm_call.id,
            reminder.id,
        )
        session.commit()

    (
        session_id,
        appointment_id,
        message_id,
        handoff_id,
        audit_id,
        call_id,
        reminder_id,
    ) = ids
    with Session(engine) as session:
        session.delete(session.get(ConversationSession, session_id))
        session.commit()
        assert session.get(Message, message_id) is None
        assert session.get(Handoff, handoff_id).session_id is None
        assert session.get(AuditLog, audit_id).session_id is None
        assert session.get(LLMCall, call_id).session_id is None

    with Session(engine) as session:
        session.delete(session.get(Appointment, appointment_id))
        session.commit()
        assert session.get(Reminder, reminder_id) is None


def test_seed_is_idempotent_and_matches_the_synthetic_dataset(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    database_url = engine.url.render_as_string(hide_password=False)
    hash_key = "synthetic-test-phone-hash-key"
    seed_date = date(2026, 12, 7)

    seed_database(database_url, "dev", hash_key, today=seed_date)
    first_counts = table_counts(engine)
    seed_database(database_url, "dev", hash_key, today=seed_date)
    second_counts = table_counts(engine)

    expected_counts = {
        "clinics": 3,
        "specialties": 8,
        "doctors": 15,
        "slots": 600,
        "patients": 10,
        "appointments": 0,
    }
    assert first_counts == expected_counts
    assert second_counts == first_counts

    with Session(engine) as session:
        phone = "+1-555-0101"
        patient = session.scalar(
            select(Patient).where(Patient.full_name == "Synthetic Patient 01")
        )
        assert patient is not None
        assert (
            patient.phone_hash
            == hmac.new(hash_key.encode(), phone.encode(), hashlib.sha256).hexdigest()
        )
        assert patient.phone_last4 == phone[-4:]

        specialties = session.scalars(select(Specialty)).all()
        assert len(specialties) == 8
        assert all(
            item.name_ur_roman and len(item.keywords) >= 2 for item in specialties
        )
        general = next(item for item in specialties if item.name == "General Practice")
        assert {"general", "aam doctor"} <= set(general.keywords)

        clinic_doctor_counts = session.execute(
            select(Doctor.clinic_id, func.count()).group_by(Doctor.clinic_id)
        ).all()
        assert sorted(count for _, count in clinic_doctor_counts) == [5, 5, 5]
        assert (
            session.scalar(select(func.count(func.distinct(Doctor.specialty_id)))) == 8
        )

        doctor_slot_counts = session.execute(
            select(Slot.doctor_id, func.count()).group_by(Slot.doctor_id)
        ).all()
        assert len(doctor_slot_counts) == 15
        assert {count for _, count in doctor_slot_counts} == {40}

        duplicates = session.execute(
            select(Slot.doctor_id, Slot.start_at)
            .group_by(Slot.doctor_id, Slot.start_at)
            .having(func.count() > 1)
        ).all()
        assert duplicates == []

        scheduled_slots = session.execute(
            select(Slot.doctor_id, Slot.start_at, Slot.end_at, Clinic.timezone)
            .join(Doctor, Doctor.id == Slot.doctor_id)
            .join(Clinic, Clinic.id == Doctor.clinic_id)
            .order_by(Slot.doctor_id, Slot.start_at)
        )
        previous_end: dict[UUID, datetime] = {}
        for doctor_id, start_at, end_at, timezone_name in scheduled_slots:
            local_start = start_at.astimezone(ZoneInfo(timezone_name))
            assert local_start.hour in {9, 10, 14, 15}
            assert local_start.minute == 0
            assert local_start.weekday() < 5
            if doctor_id in previous_end:
                assert start_at >= previous_end[doctor_id]
            previous_end[doctor_id] = end_at

        blocked_count = session.scalar(
            select(func.count())
            .select_from(Slot.__table__)
            .where(Slot.status == SlotStatus.BLOCKED)
        )
        assert blocked_count is not None and blocked_count > 0


def test_make_seed_uses_the_configured_development_database(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    database_url = engine.url.render_as_string(hide_password=False)

    run_make_seed(database_url, "synthetic-test-phone-hash-key")

    assert table_counts(engine) == {
        "clinics": 3,
        "specialties": 8,
        "doctors": 15,
        "slots": 600,
        "patients": 10,
        "appointments": 0,
    }


def test_seed_refuses_non_development_environment() -> None:
    with pytest.raises(RuntimeError, match="ENV=dev"):
        seed_database(
            "postgresql+psycopg://unused:unused@127.0.0.1:65432/unused",
            "test",
            "synthetic-test-phone-hash-key",
        )
