"""Core SQLAlchemy models for clinics, schedules, patients, and appointments."""

from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy import (
    Enum as SqlEnum,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class SlotStatus(str, Enum):
    """Availability state of a doctor's appointment slot."""

    OPEN = "open"
    HELD = "held"
    BOOKED = "booked"
    BLOCKED = "blocked"


class AppointmentStatus(str, Enum):
    """Lifecycle state of an appointment."""

    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    NO_SHOW = "no_show"


class HandoffReason(str, Enum):
    """Reason a conversation needs staff attention."""

    EMERGENCY = "emergency"
    CLINICAL = "clinical"
    AMBIGUOUS = "ambiguous"
    USER_REQUEST = "user_request"
    KB_MISS = "kb_miss"


class HandoffStatus(str, Enum):
    """Resolution state of a staff handoff."""

    OPEN = "open"
    RESOLVED = "resolved"


class Base(DeclarativeBase):
    """Base metadata for application database models."""


class Clinic(Base):
    """A synthetic clinic location."""

    __tablename__ = "clinics"

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    address: Mapped[str] = mapped_column(String(500), nullable=False)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False)
    hours_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), nullable=False)


class Specialty(Base):
    """A clinic specialty and its explicit routing keywords."""

    __tablename__ = "specialties"

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    name_ur_roman: Mapped[str | None] = mapped_column(String(120))
    keywords: Mapped[list[str]] = mapped_column(ARRAY(String(100)), nullable=False)


class Doctor(Base):
    """A synthetic doctor belonging to a clinic and specialty."""

    __tablename__ = "doctors"
    __table_args__ = (
        CheckConstraint("fee_pkr >= 0", name="ck_doctors_fee_pkr_nonnegative"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    specialty_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("specialties.id"), nullable=False
    )
    clinic_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("clinics.id"), nullable=False
    )
    fee_pkr: Mapped[int] = mapped_column(Integer, nullable=False)
    languages: Mapped[list[str]] = mapped_column(ARRAY(String(32)), nullable=False)
    bio: Mapped[str | None] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )


class Slot(Base):
    """A doctor's appointment slot."""

    __tablename__ = "slots"
    __table_args__ = (
        UniqueConstraint("doctor_id", "start_at", name="uq_slots_doctor_start_at"),
        CheckConstraint("end_at > start_at", name="ck_slots_end_after_start"),
        Index("ix_slots_held_by_session_id", "held_by_session_id"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    doctor_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("doctors.id"), nullable=False
    )
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[SlotStatus] = mapped_column(
        SqlEnum(
            SlotStatus,
            name="slot_status",
            values_callable=lambda enum_type: [item.value for item in enum_type],
        ),
        nullable=False,
        default=SlotStatus.OPEN,
        server_default=SlotStatus.OPEN.value,
    )
    held_by_session_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "sessions.id",
            name="fk_slots_held_by_session_id_sessions",
            ondelete="SET NULL",
        ),
    )
    held_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Patient(Base):
    """A synthetic patient record with a hashed phone number."""

    __tablename__ = "patients"
    __table_args__ = (UniqueConstraint("phone_hash", name="uq_patients_phone_hash"),)

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    phone_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    phone_last4: Mapped[str] = mapped_column(String(4), nullable=False)
    dob: Mapped[date] = mapped_column(Date, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Appointment(Base):
    """A patient appointment with a database-enforced confirmed-slot lock."""

    __tablename__ = "appointments"
    __table_args__ = (
        Index(
            "uq_appointments_confirmed_slot",
            "slot_id",
            unique=True,
            postgresql_where=text("status = 'confirmed'"),
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    patient_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("patients.id"), nullable=False
    )
    slot_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("slots.id"), nullable=False
    )
    status: Mapped[AppointmentStatus] = mapped_column(
        SqlEnum(
            AppointmentStatus,
            name="appointment_status",
            values_callable=lambda enum_type: [item.value for item in enum_type],
        ),
        nullable=False,
        default=AppointmentStatus.CONFIRMED,
        server_default=AppointmentStatus.CONFIRMED.value,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    cancelled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reason_category: Mapped[str | None] = mapped_column(String(100))


class ConversationSession(Base):
    """A patient-support conversation; retained if its patient is removed."""

    __tablename__ = "sessions"
    __table_args__ = (
        Index("ix_sessions_patient_id_created_at", "patient_id", "created_at"),
        Index("ix_sessions_expires_at", "expires_at"),
        CheckConstraint(
            "verification_attempts >= 0",
            name="ck_sessions_verification_attempts_nonnegative",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    patient_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("patients.id", ondelete="SET NULL")
    )
    language: Mapped[str] = mapped_column(String(16), nullable=False)
    verified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    emergency_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    verification_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    verification_locked_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class Message(Base):
    """A conversation message containing only masked content."""

    __tablename__ = "messages"
    __table_args__ = (
        Index("ix_messages_session_id_created_at", "session_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    session_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content_masked: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Handoff(Base):
    """A masked conversation summary retained after its session is deleted."""

    __tablename__ = "handoffs"
    __table_args__ = (
        Index("ix_handoffs_session_id_created_at", "session_id", "created_at"),
        Index("ix_handoffs_status_created_at", "status", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    session_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("sessions.id", ondelete="SET NULL")
    )
    reason: Mapped[HandoffReason] = mapped_column(
        SqlEnum(
            HandoffReason,
            name="handoff_reason",
            values_callable=lambda enum_type: [item.value for item in enum_type],
        ),
        nullable=False,
    )
    summary_masked: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[HandoffStatus] = mapped_column(
        SqlEnum(
            HandoffStatus,
            name="handoff_status",
            values_callable=lambda enum_type: [item.value for item in enum_type],
        ),
        nullable=False,
        default=HandoffStatus.OPEN,
        server_default=HandoffStatus.OPEN.value,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Reminder(Base):
    """A scheduled reminder deleted with its appointment."""

    __tablename__ = "reminders"
    __table_args__ = (
        UniqueConstraint(
            "appointment_id",
            "send_at",
            name="uq_reminders_appointment_send_at",
        ),
        Index("ix_reminders_appointment_id", "appointment_id"),
        Index("ix_reminders_status_send_at", "status", "send_at"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    appointment_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("appointments.id", ondelete="CASCADE"),
        nullable=False,
    )
    send_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    channel: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", server_default="pending"
    )
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


class AuditLog(Base):
    """An audit entry retaining masked metadata after session deletion."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_session_id_created_at", "session_id", "created_at"),
        Index("ix_audit_logs_created_at", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    session_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("sessions.id", ondelete="SET NULL")
    )
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    entity: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    metadata_json_masked: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class LLMCall(Base):
    """Masked usage and cost metadata retained after its session is deleted."""

    __tablename__ = "llm_calls"
    __table_args__ = (
        Index("ix_llm_calls_session_id_created_at", "session_id", "created_at"),
        Index("ix_llm_calls_created_at", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )
    session_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("sessions.id", ondelete="SET NULL")
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    cached: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    error_code: Mapped[str | None] = mapped_column(String(100))
    est_cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 8))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
