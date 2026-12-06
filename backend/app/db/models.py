"""Core SQLAlchemy models for clinics, schedules, patients, and appointments."""

from datetime import date, datetime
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
