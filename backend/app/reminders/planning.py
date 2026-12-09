"""Transactional reminder planning shared with appointment scheduling."""

from datetime import UTC, datetime, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import (
    Appointment,
    AppointmentStatus,
    Clinic,
    Doctor,
    Reminder,
    Slot,
)

REMINDER_OFFSETS = (timedelta(hours=24), timedelta(hours=2))


class ReminderAppointmentError(ValueError):
    """Raised when reminders are requested for a missing or unconfirmed booking."""


def schedule_reminders(
    session: Session,
    appointment_id: UUID,
    *,
    now: datetime,
) -> int:
    """Insert future reminders for a confirmed booking within its transaction."""
    current = _utc_datetime(now)
    record = session.execute(
        select(Appointment, Slot, Doctor, Clinic)
        .join(Slot, Slot.id == Appointment.slot_id)
        .join(Doctor, Doctor.id == Slot.doctor_id)
        .join(Clinic, Clinic.id == Doctor.clinic_id)
        .where(Appointment.id == appointment_id)
    ).first()
    if record is None:
        raise ReminderAppointmentError("Appointment does not exist")
    appointment, slot, doctor, clinic = record
    if appointment.status != AppointmentStatus.CONFIRMED:
        raise ReminderAppointmentError("Reminders require a confirmed appointment")

    local_start = slot.start_at.astimezone(ZoneInfo(clinic.timezone))
    payload_base = {
        "clinic_name": clinic.name,
        "doctor_name": doctor.name,
        "starts_at": local_start.isoformat(timespec="minutes"),
        "timezone": clinic.timezone,
    }
    created = 0
    for offset in REMINDER_OFFSETS:
        send_at = slot.start_at - offset
        if send_at < current:
            continue
        payload = {**payload_base, "offset_hours": int(offset.total_seconds() // 3600)}
        statement = (
            insert(Reminder)
            .values(
                appointment_id=appointment.id,
                send_at=send_at,
                channel=settings.reminder_channel,
                status="pending",
                payload_json=payload,
            )
            .on_conflict_do_nothing(constraint="uq_reminders_appointment_send_at")
            .returning(Reminder.id)
        )
        result = session.execute(statement)
        created += int(result.scalar_one_or_none() is not None)
        session.execute(
            update(Reminder)
            .where(
                Reminder.appointment_id == appointment.id,
                Reminder.send_at == send_at,
                Reminder.status == "cancelled",
            )
            .values(
                channel=settings.reminder_channel,
                status="pending",
                payload_json=payload,
            )
        )
    return created


def cancel_pending_reminders(session: Session, appointment_id: UUID) -> int:
    """Cancel every unsent reminder for the appointment in its transaction."""
    result = session.execute(
        update(Reminder)
        .where(
            Reminder.appointment_id == appointment_id,
            Reminder.status == "pending",
        )
        .values(status="cancelled")
    )
    return result.rowcount or 0


def _utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Reminder timestamps must be timezone-aware")
    return value.astimezone(UTC)
