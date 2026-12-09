"""PostgreSQL integration tests for migrations, constraints, and scheduling."""

import hashlib
import hmac
import os
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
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
from app.agent.graph import AgentTurn, ConversationAgent
from app.agent.tools import ClinicInfoRetriever, ToolRegistry
from app.api.runtime import ApiRuntime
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
from app.llm.base import LLMResponse, ToolCall
from app.llm.service import LLMService
from app.llm.usage import TokenPrice, UsageRecorder
from app.main import create_app
from app.reminders.channels import Notification
from app.reminders.service import NotificationDeliveryError, ReminderService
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
from fastapi.testclient import TestClient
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


def test_make_seed_refuses_non_dev_before_running_migrations() -> None:
    environment = os.environ.copy()
    environment["PATH"] = os.pathsep.join(
        [str(ROOT / ".venv" / "bin"), environment.get("PATH", "")]
    )
    environment.update(
        ENV="prod",
        DATABASE_URL=("postgresql+psycopg://unused:unused@127.0.0.1:65432/unused"),
        PHONE_HASH_KEY="synthetic-test-phone-hash-key",
        MOCK_OTP="",
    )

    result = subprocess.run(
        ["make", "seed"],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "make seed requires ENV=dev" in result.stderr
    assert "alembic upgrade head" not in result.stdout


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


class AllowAllRateLimiter:
    def consume(self, scope: str, client_id: str, limit: int, window: int) -> bool:
        return True


class DenyRateLimiter:
    def consume(self, scope: str, client_id: str, limit: int, window: int) -> bool:
        return False


class StubChatAgent:
    def handle_message(self, session_id: UUID, message: str) -> AgentTurn:
        return AgentTurn("Please confirm.", True, False)


def test_api_routes_safety_auth_catalog_and_admin(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    sessions = sessionmaker(bind=engine)
    phone_hash_key = "synthetic-api-test-phone-hash-key"
    phone = "+1-555-0142"
    dob = date(1992, 4, 17)
    with Session(engine) as session:
        session.add(
            Patient(
                full_name="Synthetic API Patient",
                phone_hash=hash_phone(phone, phone_hash_key),
                phone_last4="0142",
                dob=dob,
            )
        )
        session.add(
            Appointment(
                patient_id=records.patient_id,
                slot_id=records.slot_id,
                status=AppointmentStatus.CONFIRMED,
            )
        )
        session.add(
            AuditLog(
                actor="test",
                action="test",
                entity="appointment",
                metadata_json_masked={"phone": "[REDACTED]"},
            )
        )
        session.commit()

    verification_session_id = create_scheduling_session(
        engine, datetime.now(UTC) + timedelta(days=1)
    )
    identity = IdentityVerificationService(
        sessions,
        environment="dev",
        phone_hash_key=phone_hash_key,
        mock_otp="123456",
    )
    runtime = ApiRuntime(
        sessions=sessions,
        scheduling=SchedulingService(sessions),
        identity=identity,
        agent=StubChatAgent(),
    )
    app_settings = replace(
        settings,
        environment="dev",
        admin_token="synthetic-admin-token",
        cors_origins=("http://localhost:5173",),
        phone_hash_key=phone_hash_key,
        mock_otp="123456",
    )
    app = create_app(
        app_settings=app_settings,
        runtime_factory=lambda: runtime,
        rate_limiter=AllowAllRateLimiter(),
    )
    client = TestClient(app)

    chat_response = client.post(
        "/api/chat",
        json={"message": "I want to book an appointment", "language_hint": "roman_ur"},
        headers={"X-Request-ID": "api-integration-test"},
    )
    assert chat_response.status_code == 200
    assert chat_response.headers["x-request-id"] == "api-integration-test"
    assert chat_response.json()["quick_replies"] == ["Haan kar dein", "Nahi"]
    assert chat_response.json()["flags"] == {
        "emergency": False,
        "handoff": False,
        "needs_verification": True,
    }
    chat_session_id = UUID(chat_response.json()["session_id"])
    with Session(engine) as session:
        assert session.get(ConversationSession, chat_session_id).language == "roman_ur"

    verify_response = client.post(
        "/api/auth/verify",
        json={
            "session_id": str(verification_session_id),
            "phone": phone,
            "dob": dob.isoformat(),
            "otp": "123456",
        },
    )
    assert verify_response.status_code == 200
    assert verify_response.json()["verified"] is True
    assert phone not in verify_response.text

    clinic_response = client.get(
        "/api/clinics", headers={"Origin": "http://localhost:5173"}
    )
    assert clinic_response.status_code == 200
    assert clinic_response.headers["access-control-allow-origin"] == (
        "http://localhost:5173"
    )
    assert clinic_response.json()[0]["timezone"] == "UTC"
    doctor_response = client.get(
        "/api/doctors",
        params={"city": "Test City", "specialty": "General", "language": "en"},
    )
    assert doctor_response.status_code == 200
    assert len(doctor_response.json()) == 1
    slot_response = client.get(
        f"/api/doctors/{records.doctor_id}/slots",
        params={
            "start_at": (records.slot_start - timedelta(minutes=1)).isoformat(),
            "end_at": (records.slot_start + timedelta(hours=1)).isoformat(),
        },
    )
    assert slot_response.status_code == 200
    assert [slot["id"] for slot in slot_response.json()] == [str(records.slot_id)]
    invalid_range = client.get(
        f"/api/doctors/{records.doctor_id}/slots",
        params={
            "start_at": records.slot_start.isoformat(),
            "end_at": (records.slot_start + timedelta(days=91)).isoformat(),
        },
    )
    assert invalid_range.status_code == 422
    assert invalid_range.json()["error"]["code"] == "invalid_time_range"

    unauthorized = client.get("/api/admin/appointments")
    assert unauthorized.status_code == 401
    admin_headers = {"Authorization": "Bearer synthetic-admin-token"}
    appointments_response = client.get(
        "/api/admin/appointments", headers=admin_headers
    )
    assert appointments_response.status_code == 200
    assert len(appointments_response.json()) == 1
    assert "patient" not in appointments_response.text
    assert phone not in appointments_response.text
    audit_response = client.get("/api/admin/audit", headers=admin_headers)
    assert audit_response.status_code == 200
    assert audit_response.json()[0]["metadata_json_masked"] == {
        "phone": "[REDACTED]"
    }

    invalid_chat = client.post(
        "/api/chat",
        json={"message": "hello", "phone": phone},
    )
    assert invalid_chat.status_code == 422
    assert invalid_chat.json()["error"]["code"] == "validation_error"
    assert phone not in invalid_chat.text

    blocked_app = create_app(
        app_settings=app_settings,
        runtime_factory=lambda: runtime,
        rate_limiter=DenyRateLimiter(),
    )
    blocked_response = TestClient(blocked_app).post(
        "/api/chat", json={"message": "hello"}
    )
    assert blocked_response.status_code == 429
    assert blocked_response.headers["retry-after"] == "60"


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


class CapturingNotificationChannel:
    name = "console"

    def __init__(self) -> None:
        self.sent: list[tuple[Notification, str]] = []

    def send(self, notification: Notification, *, idempotency_key: str) -> None:
        self.sent.append((notification, idempotency_key))


def test_booking_reminders_are_scheduled_idempotently_and_sent_once(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    sessions = sessionmaker(bind=engine)
    now = records.slot_start - timedelta(hours=25)
    appointment = SchedulingService(sessions).book_appointment(
        records.patient_id, records.slot_id, now=now
    )
    channel = CapturingNotificationChannel()
    reminder_service = ReminderService(sessions, channel)

    assert (
        reminder_service.schedule_for_confirmed_appointment(
            appointment.id, now=now
        )
        == 0
    )
    with Session(engine) as session:
        reminders = list(
            session.scalars(
                select(Reminder)
                .where(Reminder.appointment_id == appointment.id)
                .order_by(Reminder.send_at)
            )
        )
        assert [reminder.send_at for reminder in reminders] == [
            records.slot_start - timedelta(hours=24),
            records.slot_start - timedelta(hours=2),
        ]
        assert all(reminder.status == "pending" for reminder in reminders)
        assert all(
            set(reminder.payload_json)
            == {"clinic_name", "doctor_name", "starts_at", "timezone", "offset_hours"}
            for reminder in reminders
        )
        assert "Synthetic Test Patient" not in str(
            [reminder.payload_json for reminder in reminders]
        )
        assert records.patient_phone_hash not in str(
            [reminder.payload_json for reminder in reminders]
        )

    due_at = records.slot_start - timedelta(hours=23)
    assert reminder_service.dispatch_due(now=due_at) == 1
    assert reminder_service.dispatch_due(now=due_at) == 0
    assert len(channel.sent) == 1
    assert "appointment logistics only" in channel.sent[0][0].body


def test_reschedule_replaces_pending_reminders_and_cancel_cleans_them_up(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    sessions = sessionmaker(bind=engine)
    service = SchedulingService(sessions)
    now = records.slot_start - timedelta(hours=25)
    appointment = service.book_appointment(
        records.patient_id, records.slot_id, now=now
    )
    new_slot_id = create_alternative_slot(engine, records, timedelta(days=2))

    service.reschedule_appointment(appointment.id, new_slot_id, now=now)

    with Session(engine) as session:
        reminders = list(
            session.scalars(
                select(Reminder)
                .where(Reminder.appointment_id == appointment.id)
                .order_by(Reminder.send_at)
            )
        )
        assert len(reminders) == 4
        assert [item.status for item in reminders] == [
            "cancelled",
            "cancelled",
            "pending",
            "pending",
        ]
        new_start = session.get(Slot, new_slot_id)
        assert new_start is not None
        new_start_at = new_start.start_at

    service.cancel_appointment(
        appointment.id,
        now=new_start_at - timedelta(hours=3),
    )

    with Session(engine) as session:
        reminders = list(
            session.scalars(
                select(Reminder).where(Reminder.appointment_id == appointment.id)
            )
        )
        assert all(reminder.status == "cancelled" for reminder in reminders)


def test_booking_less_than_one_day_ahead_skips_past_reminder(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    now = records.slot_start - timedelta(hours=12)

    appointment = SchedulingService(sessionmaker(bind=engine)).book_appointment(
        records.patient_id, records.slot_id, now=now
    )

    with Session(engine) as session:
        reminders = list(
            session.scalars(
                select(Reminder).where(Reminder.appointment_id == appointment.id)
            )
        )
    assert len(reminders) == 1
    assert reminders[0].send_at == records.slot_start - timedelta(hours=2)


def test_confirmed_booking_sends_patient_independent_confirmation(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    sessions = sessionmaker(bind=engine)
    appointment = SchedulingService(sessions).book_appointment(
        records.patient_id,
        records.slot_id,
        now=records.slot_start - timedelta(hours=25),
    )
    channel = CapturingNotificationChannel()

    ReminderService(sessions, channel).send_booking_confirmation(appointment.id)

    assert len(channel.sent) == 1
    notification, key = channel.sent[0]
    assert notification.subject == "Appointment confirmed"
    assert "Synthetic Test Clinic" in notification.body
    assert "Synthetic Test Doctor" in notification.body
    assert "Synthetic Test Patient" not in notification.body
    assert key == f"booking-confirmation:{appointment.id}"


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


class ScriptedAgentClient:
    provider = "fake"
    model = "agent-test"

    def __init__(self) -> None:
        self.responses: list[LLMResponse] = []
        self.inputs: list[list[dict[str, object]]] = []

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None = None,
        response_schema: Mapping[str, object] | None = None,
        **opts: object,
    ) -> LLMResponse:
        del tools, response_schema, opts
        self.inputs.append([dict(message) for message in messages])
        return self.responses.pop(0)


def create_agent(
    engine: Engine,
    clinic_info: ClinicInfoRetriever | None = None,
) -> tuple[SeededRecords, UUID, ScriptedAgentClient, ConversationAgent]:
    records = create_prerequisites(engine)
    sessions = sessionmaker(bind=engine)
    with Session(engine) as session:
        conversation = ConversationSession(
            patient_id=records.patient_id,
            language="en",
            verified=True,
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        session.add(conversation)
        session.commit()
        conversation_id = conversation.id

    client = ScriptedAgentClient()
    tools = ToolRegistry(
        SchedulingService(sessions),
        sessions,
        IdentityVerificationService(
            sessions,
            environment="dev",
            phone_hash_key="synthetic-agent-test-key",
            mock_otp="123456",
        ),
        clinic_info,
    )
    emergency = EmergencySafetyService(
        sessions,
        EmergencyDetector(
            FixedEmergencyClassifier(ClassifierVerdict(False, 0.99, "not urgent"))
        ),
        {"pk": "1122"},
    )
    scope = ScopeGuard(
        sessions,
        ScriptedOutputClassifier([OutputClassifierVerdict(False, 0.99, "safe")]),
    )
    agent = ConversationAgent(
        sessions,
        emergency,
        scope,
        tools,
        LLMService(client),
    )
    return records, conversation_id, client, agent


def _book_slot_response(slot_id: UUID) -> LLMResponse:
    return LLMResponse(
        provider="fake",
        model="agent-test",
        text="",
        tool_calls=(
            ToolCall(
                id="book-call",
                name="book_appointment",
                arguments={"slot_id": str(slot_id)},
            ),
        ),
    )


def test_agent_waits_for_confirmation_then_books_once_and_masks_input(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records, conversation_id, client, agent = create_agent(engine)
    client.responses = [
        _book_slot_response(records.slot_id),
        LLMResponse(
            provider="fake",
            model="agent-test",
            text="Your appointment is booked.",
        ),
    ]

    pending = agent.handle_message(
        conversation_id,
        "Please book an appointment for +1 (555) 010-1234.",
    )

    assert pending.awaiting_confirmation
    assert "not a doctor" in pending.response
    assert "<PHONE>" in str(client.inputs[0])
    assert "+1 (555) 010-1234" not in str(client.inputs[0])
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Appointment)) == 0
        user_messages = session.scalars(
            select(Message).where(
                Message.session_id == conversation_id,
                Message.role == "user",
            )
        ).all()
        assert len(user_messages) == 1
        assert "<PHONE>" in user_messages[0].content_masked
        assert "+1 (555) 010-1234" not in user_messages[0].content_masked

    completed = agent.handle_message(conversation_id, "yes")

    assert not completed.awaiting_confirmation
    assert "booked" in completed.response
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Appointment)) == 1


def test_booking_succeeds_when_confirmation_delivery_fails(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    sessions = sessionmaker(bind=engine)
    with Session(engine) as session:
        conversation = ConversationSession(
            patient_id=records.patient_id,
            language="en",
            verified=True,
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        session.add(conversation)
        session.commit()
        conversation_id = conversation.id

    class FailedConfirmation:
        def send_booking_confirmation(self, appointment_id: UUID) -> None:
            raise NotificationDeliveryError("synthetic SMTP failure")

    tools = ToolRegistry(
        SchedulingService(sessions),
        sessions,
        identity=None,
        confirmation_sender=FailedConfirmation(),
    )
    result = tools.execute(
        "book_appointment",
        {"slot_id": str(records.slot_id)},
        tools.context(conversation_id, confirmed=True),
    )

    assert result["status"] == AppointmentStatus.CONFIRMED.value
    assert result["confirmation_delivery"] == "failed"
    with Session(engine) as session:
        appointment = session.scalar(
            select(Appointment).where(Appointment.slot_id == records.slot_id)
        )
        assert appointment is not None
        assert appointment.status == AppointmentStatus.CONFIRMED


@pytest.mark.parametrize("reply", ["no", "maybe"])
def test_agent_does_not_write_after_negative_or_unclear_confirmation(
    migrated_database: tuple[Engine, Config], reply: str
) -> None:
    engine, _ = migrated_database
    records, conversation_id, client, agent = create_agent(engine)
    client.responses = [_book_slot_response(records.slot_id)]
    pending = agent.handle_message(conversation_id, "Please book an appointment.")
    assert pending.awaiting_confirmation

    result = agent.handle_message(conversation_id, reply)

    assert not result.awaiting_confirmation
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Appointment)) == 0
        slot = session.get(Slot, records.slot_id)
        assert slot is not None and slot.status == SlotStatus.OPEN


def test_agent_safety_acknowledgement_cancels_pending_write(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records, conversation_id, client, agent = create_agent(engine)
    client.responses = [_book_slot_response(records.slot_id)]
    pending = agent.handle_message(conversation_id, "Please book an appointment.")
    assert pending.awaiting_confirmation
    with Session(engine) as session:
        conversation = session.get(ConversationSession, conversation_id)
        assert conversation is not None
        conversation.emergency_active = True
        session.commit()

    result = agent.handle_message(conversation_id, "I am safe now.")

    assert not result.awaiting_confirmation
    with Session(engine) as session:
        conversation = session.get(ConversationSession, conversation_id)
        assert conversation is not None and not conversation.emergency_active
        assert session.scalar(select(func.count()).select_from(Appointment)) == 0
        slot = session.get(Slot, records.slot_id)
        assert slot is not None and slot.status == SlotStatus.OPEN


def test_agent_can_preview_cancellation_of_a_confirmed_appointment(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    records = create_prerequisites(engine)
    sessions = sessionmaker(bind=engine)
    with Session(engine) as session:
        conversation = ConversationSession(
            patient_id=records.patient_id,
            language="en",
            verified=True,
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        session.add(conversation)
        session.commit()
        conversation_id = conversation.id
    appointment = SchedulingService(sessions).book_appointment(
        records.patient_id,
        records.slot_id,
    )

    tools = ToolRegistry(
        SchedulingService(sessions),
        sessions,
        IdentityVerificationService(
            sessions,
            environment="dev",
            phone_hash_key="synthetic-agent-test-key",
            mock_otp="123456",
        ),
    )
    summary = tools.preview_action(
        "cancel_appointment",
        {"appointment_id": str(appointment.id)},
        tools.context(conversation_id),
    )

    assert "Confirm to cancel with" in summary


def test_agent_hands_off_uncited_clinic_information(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    _, conversation_id, client, agent = create_agent(engine)
    client.responses = [
        LLMResponse(
            provider="fake",
            model="agent-test",
            text="The clinics close at 5 pm.",
        )
    ]

    result = agent.handle_message(conversation_id, "What are the clinic hours?")

    assert result.handoff_flag
    assert "couldn't verify" in result.response
    with Session(engine) as session:
        handoffs = session.scalars(
            select(Handoff).where(
                Handoff.session_id == conversation_id,
                Handoff.reason == HandoffReason.KB_MISS,
            )
        ).all()
        assert len(handoffs) == 1


class StaticClinicInfoRetriever:
    def retrieve(
        self, query: str, language: str
    ) -> Sequence[Mapping[str, object]]:
        return [
            {
                "title": "Opening Hours and Local Time",
                "section": "Weekly schedule",
                "source": "opening-hours.md",
                "content": "Weekdays, 09:00 to 17:00 in local time.",
                "score": 0.91,
                "citation": "[Opening Hours and Local Time]",
                "handoff_required": False,
            }
        ]


def test_agent_answers_clinic_questions_only_with_retrieved_citations(
    migrated_database: tuple[Engine, Config],
) -> None:
    engine, _ = migrated_database
    _, conversation_id, client, agent = create_agent(
        engine,
        clinic_info=StaticClinicInfoRetriever(),
    )
    client.responses = [
        LLMResponse(
            provider="fake",
            model="agent-test",
            text="",
            tool_calls=(
                ToolCall(
                    id="info-call",
                    name="get_clinic_info",
                    arguments={"query": "opening hours"},
                ),
            ),
        ),
        LLMResponse(
            provider="fake",
            model="agent-test",
            text="Clinics are open on weekdays, 09:00 to 17:00 local time. "
            "[Opening Hours and Local Time]",
        ),
    ]

    result = agent.handle_message(conversation_id, "What are clinic hours?")

    assert not result.handoff_flag
    assert "[Opening Hours and Local Time]" in result.response
    assert "09:00 to 17:00" in result.response
