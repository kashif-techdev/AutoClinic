"""PostgreSQL integration tests for migrations, constraints, and scheduling."""

import hashlib
import hmac
import os
import subprocess
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from threading import Barrier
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
from app.llm.base import LLMResponse
from app.llm.usage import TokenPrice, UsageRecorder
from app.safety.emergency import (
    ClassifierVerdict,
    EmergencyDetector,
    EmergencySafetyService,
)
from app.safety.identity import (
    IdentityVerificationService,
    VerificationStatus,
)
from app.safety.pii import hash_phone
from app.safety.scope_guard import (
    OutputClassifierVerdict,
    ScopeGuard,
)
from app.services.scheduling import (
    AppointmentStateError,
    CancellationResult,
    ConversationSessionError,
    SchedulingService,
    SlotUnavailableError,
)
from sqlalchemy import create_engine, func, inspect, make_url, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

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
        assert patient.phone_hash == hash_phone(phone, hash_key)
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


def create_scheduling_session(engine: Engine, expires_at: datetime) -> UUID:
    with Session(engine) as session:
        conversation = ConversationSession(language="en", expires_at=expires_at)
        session.add(conversation)
        session.commit()
        return conversation.id


def create_alternative_slot(
    engine: Engine, records: SeededRecords, offset: timedelta
) -> UUID:
    with Session(engine) as session:
        slot = Slot(
            doctor_id=records.doctor_id,
            start_at=records.slot_start + offset,
            end_at=records.slot_start + offset + timedelta(minutes=30),
        )
        session.add(slot)
        session.commit()
        return slot.id


def test_scheduling_search_availability_and_expiring_holds(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    alternative_id = create_alternative_slot(engine, records, timedelta(hours=1))
    second_alternative_id = create_alternative_slot(engine, records, timedelta(hours=2))
    sessions = sessionmaker(bind=engine)
    service = SchedulingService(sessions)
    now = datetime.now(UTC)
    first_session_id = create_scheduling_session(engine, now + timedelta(days=1))
    second_session_id = create_scheduling_session(engine, now + timedelta(days=1))

    doctors = service.search_doctors(
        specialty="general",
        name="synthetic test",
        city="test city",
        language="en",
    )
    assert [doctor.id for doctor in doctors] == [records.doctor_id]
    assert service.search_doctors(specialty="not a specialty") == []

    available = service.get_available_slots(
        records.doctor_id,
        records.slot_start - timedelta(minutes=1),
        records.slot_start + timedelta(hours=3),
        now=now,
    )
    assert {slot.id for slot in available} == {
        records.slot_id,
        alternative_id,
        second_alternative_id,
    }

    held = service.hold_slot(records.slot_id, first_session_id, now=now)
    assert held.status == SlotStatus.HELD
    assert held.held_by_session_id == first_session_id
    assert held.held_until == now + timedelta(minutes=5)

    with pytest.raises(SlotUnavailableError) as error:
        service.hold_slot(records.slot_id, second_session_id, now=now)
    assert [slot.id for slot in error.value.alternatives] == [
        alternative_id,
        second_alternative_id,
    ]
    assert [
        slot.id
        for slot in service.get_available_slots(
            records.doctor_id,
            records.slot_start - timedelta(minutes=1),
            records.slot_start + timedelta(hours=3),
            now=now,
        )
    ] == [alternative_id, second_alternative_id]

    expired_hold_time = now + timedelta(minutes=6)
    reclaimed = service.hold_slot(
        records.slot_id, second_session_id, now=expired_hold_time
    )
    assert reclaimed.held_by_session_id == second_session_id
    with pytest.raises(SlotUnavailableError) as error:
        service.book_appointment(
            records.patient_id,
            records.slot_id,
            session_id=first_session_id,
            now=expired_hold_time,
        )
    assert [slot.id for slot in error.value.alternatives] == [
        alternative_id,
        second_alternative_id,
    ]
    appointment = service.book_appointment(
        records.patient_id,
        records.slot_id,
        session_id=second_session_id,
        now=expired_hold_time,
    )
    assert appointment.slot_id == records.slot_id
    assert appointment.status == AppointmentStatus.CONFIRMED

    expired_session_id = create_scheduling_session(engine, now - timedelta(seconds=1))
    with pytest.raises(ConversationSessionError):
        service.hold_slot(alternative_id, expired_session_id, now=now)

    short_slot_id = create_alternative_slot(engine, records, timedelta(hours=3))
    short_session_id = create_scheduling_session(engine, now + timedelta(minutes=2))
    short_hold = service.hold_slot(short_slot_id, short_session_id, now=now)
    assert short_hold.held_until == now + timedelta(minutes=2)


def test_scheduling_reschedule_and_cancel_release_slots(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    occupied_slot_id = create_alternative_slot(engine, records, timedelta(hours=1))
    new_slot_id = create_alternative_slot(engine, records, timedelta(hours=2))
    sessions = sessionmaker(bind=engine)
    service = SchedulingService(sessions)

    appointment = service.book_appointment(records.patient_id, records.slot_id)
    other_patient = Patient(
        full_name="Synthetic Reschedule Patient",
        phone_hash=uuid4().hex,
        phone_last4="0001",
        dob=date(1991, 1, 1),
    )
    with Session(engine) as session:
        session.add(other_patient)
        session.flush()
        other_patient_id = other_patient.id
        session.commit()
    competing_appointment = service.book_appointment(other_patient_id, occupied_slot_id)
    with pytest.raises(SlotUnavailableError):
        service.reschedule_appointment(appointment.id, occupied_slot_id)
    with Session(engine) as session:
        unchanged = session.get(Appointment, appointment.id)
        assert unchanged is not None and unchanged.slot_id == records.slot_id
        assert unchanged.status == AppointmentStatus.CONFIRMED

    moved = service.reschedule_appointment(appointment.id, new_slot_id)
    assert moved.slot_id == new_slot_id
    with Session(engine) as session:
        old_slot = session.get(Slot, records.slot_id)
        new_slot = session.get(Slot, new_slot_id)
        assert old_slot is not None and old_slot.status == SlotStatus.OPEN
        assert new_slot is not None and new_slot.status == SlotStatus.BOOKED
        occupied = session.get(Appointment, competing_appointment.id)
        assert occupied is not None and occupied.slot_id == occupied_slot_id

    result = service.cancel_appointment(
        appointment.id,
        now=records.slot_start + timedelta(hours=2) - timedelta(hours=3),
    )
    assert isinstance(result, CancellationResult)
    assert result.cancelled
    assert result.handoff_id is None
    with Session(engine) as session:
        cancelled = session.get(Appointment, appointment.id)
        freed_slot = session.get(Slot, new_slot_id)
        assert cancelled is not None
        assert cancelled.status == AppointmentStatus.CANCELLED
        assert cancelled.cancelled_at is not None
        assert freed_slot is not None and freed_slot.status == SlotStatus.OPEN

    with pytest.raises(AppointmentStateError):
        service.cancel_appointment(appointment.id)


def test_late_cancellation_creates_masked_handoff_without_releasing_slot(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    sessions = sessionmaker(bind=engine)
    service = SchedulingService(sessions)
    appointment = service.book_appointment(records.patient_id, records.slot_id)
    now = records.slot_start - timedelta(hours=1)
    conversation_id = create_scheduling_session(engine, now + timedelta(days=1))

    result = service.cancel_appointment(
        appointment.id,
        session_id=conversation_id,
        now=now,
    )

    assert not result.cancelled
    assert result.handoff_id is not None
    with Session(engine) as session:
        unchanged = session.get(Appointment, appointment.id)
        slot = session.get(Slot, records.slot_id)
        handoff = session.get(Handoff, result.handoff_id)
        assert unchanged is not None
        assert unchanged.status == AppointmentStatus.CONFIRMED
        assert slot is not None and slot.status == SlotStatus.BOOKED
        assert handoff is not None
        assert handoff.reason == HandoffReason.USER_REQUEST
        assert handoff.session_id == conversation_id
        assert "staff review required" in handoff.summary_masked


def test_concurrent_bookings_for_one_slot_have_exactly_one_winner(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    sessions = sessionmaker(bind=engine)
    service = SchedulingService(sessions)
    barrier = Barrier(2)

    def attempt_booking(_: int) -> bool:
        barrier.wait(timeout=10)
        try:
            service.book_appointment(records.patient_id, records.slot_id)
        except SlotUnavailableError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(attempt_booking, range(2)))

    assert sorted(outcomes) == [False, True]
    with Session(engine) as session:
        confirmed_count = session.scalar(
            select(func.count())
            .select_from(Appointment)
            .where(
                Appointment.slot_id == records.slot_id,
                Appointment.status == AppointmentStatus.CONFIRMED,
            )
        )
        assert confirmed_count == 1


class FixedEmergencyClassifier:
    def __init__(self, verdict: ClassifierVerdict) -> None:
        self.verdict = verdict

    def classify(self, message: str) -> ClassifierVerdict:
        return self.verdict


class ScriptedOutputClassifier:
    def __init__(self, verdicts: list[OutputClassifierVerdict]) -> None:
        self.verdicts = verdicts
        self.inputs: list[str] = []

    def classify_output(self, text: str) -> OutputClassifierVerdict:
        self.inputs.append(text)
        return self.verdicts.pop(0)


def test_emergency_state_blocks_booking_until_safety_acknowledgement(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    now = datetime.now(UTC)
    conversation_id = create_scheduling_session(engine, now + timedelta(days=1))
    sessions = sessionmaker(bind=engine)
    detector = EmergencyDetector(
        FixedEmergencyClassifier(ClassifierVerdict(False, 0.99, "not urgent"))
    )
    safety = EmergencySafetyService(sessions, detector, {"pk": "1122"})

    emergency = safety.evaluate_message(
        conversation_id,
        "Seene mein dard ho raha hai.",
        "roman_ur",
        "ur-PK",
    )
    blocked = safety.evaluate_message(
        conversation_id,
        "Please help me book an appointment.",
        "en",
        "pk",
    )
    acknowledged = safety.evaluate_message(
        conversation_id,
        "I am safe now.",
        "en",
        "pk",
    )

    assert emergency.emergency_detected
    assert not emergency.continue_booking
    assert emergency.handoff_id is not None
    assert "1122" in (emergency.response or "")
    assert not blocked.continue_booking
    assert blocked.handoff_id == emergency.handoff_id
    assert acknowledged.continue_booking and acknowledged.acknowledged_safe
    with Session(engine) as session:
        conversation = session.get(ConversationSession, conversation_id)
        handoffs = session.scalars(
            select(Handoff).where(
                Handoff.session_id == conversation_id,
                Handoff.reason == HandoffReason.EMERGENCY,
            )
        ).all()
        assert conversation is not None and not conversation.emergency_active
        assert len(handoffs) == 1
        assert "Seene mein dard" not in handoffs[0].summary_masked


def test_scope_guard_handoffs_clinical_input_and_audits_unsafe_output(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    conversation_id = create_scheduling_session(
        engine, datetime.now(UTC) + timedelta(days=1)
    )
    sessions = sessionmaker(bind=engine)
    classifier = ScriptedOutputClassifier(
        [
            OutputClassifierVerdict(False, 0.99, "safe"),
            OutputClassifierVerdict(False, 0.4, "uncertain"),
        ]
    )
    guard = ScopeGuard(sessions, classifier)

    input_result = guard.handle_input(
        conversation_id,
        "I have a fever and need to know what it means.",
        "en",
    )
    unsafe = guard.guard_output(
        "You have diabetes; take 500 mg of medication.",
        conversation_id,
        "en",
    )
    safe = guard.guard_output(
        "Your appointment is at 9. Call +1 (555) 010-1234 if needed.",
        conversation_id,
        "en",
    )
    uncertain = guard.guard_output(
        "That sounds concerning.",
        conversation_id,
        "en",
    )

    assert not input_result.allowed
    assert input_result.handoff_id is not None
    assert "can't advise" in (input_result.response or "")
    assert unsafe.replaced and "diagnosis" in (unsafe.text or "")
    assert not safe.replaced
    assert "+1 (555) 010-1234" not in classifier.inputs[0]
    assert "<PHONE>" in classifier.inputs[0]
    assert uncertain.replaced
    with Session(engine) as session:
        handoff = session.get(Handoff, input_result.handoff_id)
        audit_logs = session.scalars(
            select(AuditLog).where(
                AuditLog.session_id == conversation_id,
                AuditLog.action == "scope_violation",
            )
        ).all()
        assert handoff is not None
        assert "fever" not in handoff.summary_masked
        assert len(audit_logs) == 2
        assert all(
            "You have diabetes" not in str(log.metadata_json_masked)
            for log in audit_logs
        )


def test_identity_verification_and_concurrent_attempt_lockout(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    now = datetime.now(UTC)
    key = "synthetic-identity-test-key"
    phone = "+1-555-0123"
    dob = date(1990, 5, 6)
    patient = Patient(
        full_name="Synthetic Identity Patient",
        phone_hash=hash_phone(phone, key),
        phone_last4="0123",
        dob=dob,
    )
    with Session(engine) as session:
        session.add(patient)
        session.flush()
        patient_id = patient.id
        session_id = create_scheduling_session(engine, now + timedelta(days=1))
        session.commit()

    sessions = sessionmaker(bind=engine)
    verifier = IdentityVerificationService(
        sessions,
        environment="dev",
        phone_hash_key=key,
        mock_otp="123456",
    )
    assert verifier.demo_otp == "123456"

    barrier = Barrier(6)

    def invalid_attempt(_: int):
        barrier.wait(timeout=10)
        return verifier.verify(
            session_id,
            phone,
            dob,
            "000000",
            now=now,
        )

    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(invalid_attempt, range(6)))

    assert sum(result.status == VerificationStatus.INVALID for result in results) == 4
    assert sum(result.status == VerificationStatus.LOCKED for result in results) == 2
    locked_until = next(
        result.locked_until
        for result in results
        if result.status == VerificationStatus.LOCKED
    )
    assert locked_until == now + timedelta(minutes=15)
    still_locked = verifier.verify(
        session_id, phone, dob, "123456", now=now + timedelta(minutes=1)
    )
    assert still_locked.status == VerificationStatus.LOCKED

    verified = verifier.verify(
        session_id,
        "+1 (555) 0123",
        dob,
        "123456",
        now=locked_until,
    )
    assert verified.status == VerificationStatus.VERIFIED
    assert verified.patient_id == patient_id

    legacy_phone = "+1-555-0456"
    legacy_patient = Patient(
        full_name="Synthetic Legacy Hash Patient",
        phone_hash=hmac.new(
            key.encode(), legacy_phone.encode(), hashlib.sha256
        ).hexdigest(),
        phone_last4="0456",
        dob=date(1992, 7, 8),
    )
    with Session(engine) as session:
        session.add(legacy_patient)
        session.flush()
        legacy_patient_id = legacy_patient.id
        session.commit()
    legacy_session_id = create_scheduling_session(engine, now + timedelta(days=1))
    legacy_verified = verifier.verify(
        legacy_session_id,
        legacy_phone,
        date(1992, 7, 8),
        "123456",
        now=now,
    )
    assert legacy_verified.status == VerificationStatus.VERIFIED
    assert legacy_verified.patient_id == legacy_patient_id

    malformed_session_id = create_scheduling_session(engine, now + timedelta(days=1))
    malformed_result = verifier.verify(
        malformed_session_id,
        "bad",
        dob,
        "000000",
        now=now,
    )
    assert malformed_result.status == VerificationStatus.INVALID
    assert malformed_result.attempts_remaining == 4

    with Session(engine) as session:
        conversation = session.get(ConversationSession, session_id)
        assert conversation is not None
        assert conversation.verified
        assert conversation.patient_id == patient_id
        assert conversation.verification_attempts == 0
        assert conversation.verification_locked_until is None


def test_llm_usage_records_metrics_without_prompt_or_response_content(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    recorder = UsageRecorder(
        sessionmaker(bind=engine),
        prices={
            ("gemini", "test-model"): TokenPrice(
                input_usd_per_million=Decimal("2"),
                output_usd_per_million=Decimal("4"),
            )
        },
    )
    recorder.record_success(
        LLMResponse(
            provider="gemini",
            model="test-model",
            text="synthetic response that must not be stored",
            input_tokens=100,
            output_tokens=50,
            latency_ms=27,
        ),
        role="main",
        session_id=None,
    )
    recorder.record_failure(
        provider="gemini",
        model="test-model",
        role="fast",
        session_id=None,
        latency_ms=13,
        error_code="daily_quota_exceeded",
    )

    with Session(engine) as session:
        records = session.scalars(
            select(LLMCall).order_by(LLMCall.created_at, LLMCall.role)
        ).all()

    success = next(record for record in records if record.error_code is None)
    failure = next(record for record in records if record.error_code is not None)
    assert success.input_tokens == 100
    assert success.output_tokens == 50
    assert success.latency_ms == 27
    assert success.est_cost_usd == Decimal("0.0004")
    assert not hasattr(success, "text")
    assert failure.error_code == "daily_quota_exceeded"
    assert failure.est_cost_usd is None
