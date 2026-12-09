"""Reminder delivery and immediate booking confirmations."""

import logging
import smtplib
from datetime import UTC, datetime
from typing import TypeAlias
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import (
    Appointment,
    AppointmentStatus,
    Clinic,
    Doctor,
    Reminder,
    Slot,
)
from app.reminders.channels import Notification, NotificationChannel
from app.reminders.planning import (
    ReminderAppointmentError,
    cancel_pending_reminders,
    schedule_reminders,
)

SessionFactory: TypeAlias = sessionmaker[Session]
logger = logging.getLogger(__name__)


class ReminderPayload(BaseModel):
    """Strict, patient-independent logistics saved for a reminder."""

    model_config = ConfigDict(extra="forbid")

    clinic_name: str
    doctor_name: str
    starts_at: str
    timezone: str
    offset_hours: int


class NotificationDeliveryError(RuntimeError):
    """Raised when a booking confirmation cannot be sent by its transport."""


class ReminderService:
    """Schedule, cancel, and dispatch appointment notifications."""

    def __init__(
        self, sessions: SessionFactory, channel: NotificationChannel
    ) -> None:
        self._sessions = sessions
        self._channel = channel

    def schedule_for_confirmed_appointment(
        self, appointment_id: UUID, *, now: datetime | None = None
    ) -> int:
        """Idempotently ensure future T−24h and T−2h reminders exist."""
        current = _utc_datetime(now)
        with self._sessions() as session, session.begin():
            return schedule_reminders(session, appointment_id, now=current)

    def cancel_for_appointment(self, appointment_id: UUID) -> int:
        """Cancel pending reminders after cancellation or before rescheduling."""
        with self._sessions() as session, session.begin():
            return cancel_pending_reminders(session, appointment_id)

    def refresh_after_reschedule(
        self, appointment_id: UUID, *, now: datetime | None = None
    ) -> int:
        """Replace pending reminders with times for the appointment's new slot."""
        current = _utc_datetime(now)
        with self._sessions() as session, session.begin():
            cancel_pending_reminders(session, appointment_id)
            return schedule_reminders(session, appointment_id, now=current)

    def send_booking_confirmation(self, appointment_id: UUID) -> None:
        """Send a patient-independent confirmation for a confirmed booking."""
        with self._sessions() as session:
            record = _appointment_details(session, appointment_id)
            appointment, slot, doctor, clinic = record
            if appointment.status != AppointmentStatus.CONFIRMED:
                raise ReminderAppointmentError(
                    "Confirmation requires a confirmed appointment"
                )
            payload = _payload_from_details(slot, doctor, clinic, offset_hours=0)

        try:
            self._channel.send(
                Notification(
                    subject="Appointment confirmed",
                    body=_render_body(payload, confirmation=True),
                ),
                idempotency_key=f"booking-confirmation:{appointment_id}",
            )
        except (OSError, smtplib.SMTPException, ValueError) as exc:
            raise NotificationDeliveryError(
                "The appointment was saved but confirmation delivery failed"
            ) from exc

    def dispatch_due(
        self, *, now: datetime | None = None, limit: int = 100
    ) -> int:
        """Send due reminders under row locks and mark them sent atomically."""
        current = _utc_datetime(now)
        if limit < 1:
            raise ValueError("limit must be at least one")

        sent = 0
        while sent < limit:
            with self._sessions() as session, session.begin():
                reminder = session.scalar(
                    select(Reminder)
                    .where(
                        Reminder.status == "pending",
                        Reminder.send_at <= current,
                    )
                    .order_by(Reminder.send_at, Reminder.id)
                    .limit(1)
                    .with_for_update(skip_locked=True)
                )
                if reminder is None:
                    return sent

                appointment = session.get(Appointment, reminder.appointment_id)
                if (
                    appointment is None
                    or appointment.status != AppointmentStatus.CONFIRMED
                ):
                    reminder.status = "cancelled"
                    continue
                try:
                    payload = ReminderPayload.model_validate(reminder.payload_json)
                except ValidationError:
                    logger.error(
                        "Reminder %s has invalid stored logistics; marking failed",
                        reminder.id,
                    )
                    reminder.status = "failed"
                    continue
                self._channel.send(
                    Notification(
                        subject="Appointment reminder",
                        body=_render_body(payload, confirmation=False),
                    ),
                    idempotency_key=f"reminder:{reminder.id}",
                )
                reminder.status = "sent"
                session.flush()
                sent += 1
        return sent


def _appointment_details(
    session: Session, appointment_id: UUID
) -> tuple[Appointment, Slot, Doctor, Clinic]:
    record = session.execute(
        select(Appointment, Slot, Doctor, Clinic)
        .join(Slot, Slot.id == Appointment.slot_id)
        .join(Doctor, Doctor.id == Slot.doctor_id)
        .join(Clinic, Clinic.id == Doctor.clinic_id)
        .where(Appointment.id == appointment_id)
    ).first()
    if record is None:
        raise ReminderAppointmentError("Appointment does not exist")
    return record[0], record[1], record[2], record[3]


def _payload_from_details(
    slot: Slot, doctor: Doctor, clinic: Clinic, *, offset_hours: int
) -> ReminderPayload:
    local_start = slot.start_at.astimezone(ZoneInfo(clinic.timezone))
    return ReminderPayload(
        clinic_name=clinic.name,
        doctor_name=doctor.name,
        starts_at=local_start.isoformat(timespec="minutes"),
        timezone=clinic.timezone,
        offset_hours=offset_hours,
    )


def _render_body(payload: ReminderPayload, *, confirmation: bool) -> str:
    lead = (
        "Your appointment is confirmed."
        if confirmation
        else f"Your appointment is in {payload.offset_hours} hours."
    )
    return (
        f"{lead}\n"
        f"Clinic: {payload.clinic_name}\n"
        f"Doctor: {payload.doctor_name}\n"
        f"Local time: {payload.starts_at} ({payload.timezone})\n"
        "This message contains appointment logistics only."
    )


def _utc_datetime(value: datetime | None) -> datetime:
    result = value or datetime.now(UTC)
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("Reminder timestamps must be timezone-aware")
    return result.astimezone(UTC)
