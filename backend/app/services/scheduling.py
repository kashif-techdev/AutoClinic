"""Database-backed scheduling operations with no LLM dependencies."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TypeAlias
from uuid import UUID

from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.sql.elements import ColumnElement

from app.db.models import (
    Appointment,
    AppointmentStatus,
    Clinic,
    ConversationSession,
    Doctor,
    Handoff,
    HandoffReason,
    Slot,
    SlotStatus,
    Specialty,
)
from app.reminders.planning import cancel_pending_reminders, schedule_reminders

DEFAULT_HOLD_TTL = timedelta(minutes=5)
CANCELLATION_CUTOFF = timedelta(hours=2)
SessionFactory: TypeAlias = sessionmaker[Session]


class SchedulingError(Exception):
    """Base error for scheduling operations."""


class SlotNotFoundError(SchedulingError):
    """Raised when a requested slot does not exist."""


class AppointmentNotFoundError(SchedulingError):
    """Raised when a requested appointment does not exist."""


class AppointmentStateError(SchedulingError):
    """Raised when an appointment is not in a state that permits the operation."""


class ConversationSessionError(SchedulingError):
    """Raised when a hold is requested for a missing or expired session."""


@dataclass(frozen=True)
class SlotAlternative:
    """A detached summary of an available alternative slot."""

    id: UUID
    start_at: datetime
    end_at: datetime


class SlotUnavailableError(SchedulingError):
    """Raised when a slot cannot be held or booked."""

    def __init__(
        self, message: str, alternatives: tuple[SlotAlternative, ...] = ()
    ) -> None:
        super().__init__(message)
        self.alternatives = alternatives


@dataclass(frozen=True)
class CancellationResult:
    """Result of a cancellation, including staff handoff when policy blocks it."""

    appointment_id: UUID
    cancelled: bool
    handoff_id: UUID | None = None


def _utc_datetime(value: datetime | None) -> datetime:
    result = value or datetime.now(UTC)
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("Scheduling timestamps must be timezone-aware")
    return result.astimezone(UTC)


def _available_status(now: datetime) -> ColumnElement[bool]:
    return or_(
        Slot.status == SlotStatus.OPEN,
        and_(
            Slot.status == SlotStatus.HELD,
            or_(Slot.held_until.is_(None), Slot.held_until <= now),
        ),
    )


def _can_claim_slot(slot: Slot, now: datetime, session_id: UUID | None) -> bool:
    if slot.status == SlotStatus.OPEN:
        return True
    if slot.status != SlotStatus.HELD:
        return False
    if slot.held_until is None or slot.held_until <= now:
        return True
    return session_id is not None and slot.held_by_session_id == session_id


def _clear_hold(slot: Slot) -> None:
    slot.held_by_session_id = None
    slot.held_until = None


def _alternatives(
    session: Session, slot: Slot, now: datetime
) -> tuple[SlotAlternative, ...]:
    statement = (
        select(Slot.id, Slot.start_at, Slot.end_at)
        .join(Doctor, Doctor.id == Slot.doctor_id)
        .where(
            Slot.doctor_id == slot.doctor_id,
            Slot.id != slot.id,
            Doctor.active.is_(True),
            Slot.start_at > now,
            _available_status(now),
        )
        .order_by(Slot.start_at, Slot.id)
        .limit(3)
    )
    return tuple(SlotAlternative(*row) for row in session.execute(statement).all())


def _is_confirmed_slot_conflict(error: IntegrityError) -> bool:
    diagnostic = getattr(error.orig, "diag", None)
    return (
        getattr(diagnostic, "constraint_name", None) == "uq_appointments_confirmed_slot"
    )


class SchedulingService:
    """Search and mutate scheduling records using short database transactions."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    def search_doctors(
        self,
        *,
        specialty: str | None = None,
        name: str | None = None,
        city: str | None = None,
        language: str | None = None,
    ) -> list[Doctor]:
        """Find active doctors matching supplied specialty, name, city, or language."""
        statement = (
            select(Doctor)
            .join(Specialty, Specialty.id == Doctor.specialty_id)
            .join(Clinic, Clinic.id == Doctor.clinic_id)
            .where(Doctor.active.is_(True))
        )
        filters = []
        if specialty and specialty.strip():
            value = specialty.strip()
            filters.append(
                or_(
                    Specialty.name.ilike(f"%{value}%"),
                    Specialty.name_ur_roman.ilike(f"%{value}%"),
                    func.array_to_string(Specialty.keywords, " ").ilike(f"%{value}%"),
                )
            )
        if name and name.strip():
            filters.append(Doctor.name.ilike(f"%{name.strip()}%"))
        if city and city.strip():
            filters.append(Clinic.city.ilike(f"%{city.strip()}%"))
        if language and language.strip():
            filters.append(Doctor.languages.contains([language.strip().lower()]))
        if filters:
            statement = statement.where(*filters)
        statement = statement.order_by(Doctor.name, Doctor.id)
        with self._sessions() as session:
            doctors = list(session.scalars(statement).all())
            session.expunge_all()
            return doctors

    def get_available_slots(
        self,
        doctor_id: UUID,
        start_at: datetime,
        end_at: datetime,
        *,
        now: datetime | None = None,
    ) -> list[Slot]:
        """Return open or expired-held slots in the half-open aware time range."""
        start = _utc_datetime(start_at)
        end = _utc_datetime(end_at)
        current = _utc_datetime(now)
        if start >= end:
            raise ValueError("start_at must be earlier than end_at")

        statement = (
            select(Slot)
            .join(Doctor, Doctor.id == Slot.doctor_id)
            .where(
                Slot.doctor_id == doctor_id,
                Doctor.active.is_(True),
                Slot.start_at >= start,
                Slot.start_at < end,
                Slot.start_at > current,
                _available_status(current),
            )
            .order_by(Slot.start_at, Slot.id)
        )
        with self._sessions() as session:
            slots = list(session.scalars(statement).all())
            session.expunge_all()
            return slots

    def hold_slot(
        self,
        slot_id: UUID,
        session_id: UUID,
        ttl: timedelta = DEFAULT_HOLD_TTL,
        *,
        now: datetime | None = None,
    ) -> Slot:
        """Hold an available slot for a live session until the TTL expires."""
        current = _utc_datetime(now)
        if ttl <= timedelta(0):
            raise ValueError("ttl must be greater than zero")

        with self._sessions() as session, session.begin():
            conversation = session.get(ConversationSession, session_id)
            if conversation is None or conversation.expires_at <= current:
                raise ConversationSessionError(
                    "A live conversation session is required to hold a slot"
                )

            slot = session.scalar(
                select(Slot).where(Slot.id == slot_id).with_for_update()
            )
            if slot is None:
                raise SlotNotFoundError(f"Slot {slot_id} does not exist")
            doctor = session.get(Doctor, slot.doctor_id)
            if (
                doctor is None
                or not doctor.active
                or slot.start_at <= current
                or not _can_claim_slot(slot, current, session_id)
            ):
                raise SlotUnavailableError(
                    "Slot is no longer available",
                    _alternatives(session, slot, current),
                )

            slot.status = SlotStatus.HELD
            slot.held_by_session_id = session_id
            slot.held_until = min(current + ttl, conversation.expires_at)
            session.flush()
            session.expunge(slot)
            return slot

    def book_appointment(
        self,
        patient_id: UUID,
        slot_id: UUID,
        *,
        session_id: UUID | None = None,
        now: datetime | None = None,
    ) -> Appointment:
        """Lock and book a slot, translating database uniqueness conflicts."""
        current = _utc_datetime(now)
        try:
            with self._sessions() as session, session.begin():
                slot = session.scalar(
                    select(Slot).where(Slot.id == slot_id).with_for_update()
                )
                if slot is None:
                    raise SlotNotFoundError(f"Slot {slot_id} does not exist")
                doctor = session.get(Doctor, slot.doctor_id)
                if (
                    doctor is None
                    or not doctor.active
                    or slot.start_at <= current
                    or not _can_claim_slot(slot, current, session_id)
                ):
                    raise SlotUnavailableError(
                        "Slot is no longer available",
                        _alternatives(session, slot, current),
                    )

                appointment = Appointment(
                    patient_id=patient_id,
                    slot_id=slot.id,
                    status=AppointmentStatus.CONFIRMED,
                )
                slot.status = SlotStatus.BOOKED
                _clear_hold(slot)
                session.add(appointment)
                session.flush()
                schedule_reminders(session, appointment.id, now=current)
                session.expunge(appointment)
                return appointment
        except IntegrityError as error:
            if not _is_confirmed_slot_conflict(error):
                raise
            alternatives = self._alternatives_for_slot(slot_id, current)
            raise SlotUnavailableError(
                "Slot is already booked", alternatives
            ) from error

    def reschedule_appointment(
        self,
        appointment_id: UUID,
        new_slot_id: UUID,
        *,
        session_id: UUID | None = None,
        now: datetime | None = None,
    ) -> Appointment:
        """Move a confirmed appointment atomically to another available slot."""
        current = _utc_datetime(now)
        try:
            with self._sessions() as session, session.begin():
                appointment = session.scalar(
                    select(Appointment)
                    .where(Appointment.id == appointment_id)
                    .with_for_update()
                )
                if appointment is None:
                    raise AppointmentNotFoundError(
                        f"Appointment {appointment_id} does not exist"
                    )
                if appointment.status != AppointmentStatus.CONFIRMED:
                    raise AppointmentStateError(
                        "Only confirmed appointments can be rescheduled"
                    )
                if appointment.slot_id == new_slot_id:
                    session.expunge(appointment)
                    return appointment

                slot_ids = sorted((appointment.slot_id, new_slot_id))
                locked_slots = session.scalars(
                    select(Slot)
                    .where(Slot.id.in_(slot_ids))
                    .order_by(Slot.id)
                    .with_for_update()
                ).all()
                slots = {slot.id: slot for slot in locked_slots}
                if len(slots) != 2:
                    raise SlotNotFoundError("Current or requested slot does not exist")
                old_slot = slots[appointment.slot_id]
                new_slot = slots[new_slot_id]
                if old_slot.status != SlotStatus.BOOKED:
                    raise AppointmentStateError(
                        "Confirmed appointment does not have a booked slot"
                    )
                doctor = session.get(Doctor, new_slot.doctor_id)
                if (
                    doctor is None
                    or not doctor.active
                    or new_slot.start_at <= current
                    or not _can_claim_slot(new_slot, current, session_id)
                ):
                    raise SlotUnavailableError(
                        "Requested slot is no longer available",
                        _alternatives(session, new_slot, current),
                    )

                old_slot.status = SlotStatus.OPEN
                _clear_hold(old_slot)
                new_slot.status = SlotStatus.BOOKED
                _clear_hold(new_slot)
                appointment.slot_id = new_slot.id
                session.flush()
                cancel_pending_reminders(session, appointment.id)
                schedule_reminders(session, appointment.id, now=current)
                session.expunge(appointment)
                return appointment
        except IntegrityError as error:
            if not _is_confirmed_slot_conflict(error):
                raise
            alternatives = self._alternatives_for_slot(new_slot_id, current)
            raise SlotUnavailableError(
                "Requested slot is already booked", alternatives
            ) from error

    def cancel_appointment(
        self,
        appointment_id: UUID,
        *,
        session_id: UUID | None = None,
        now: datetime | None = None,
    ) -> CancellationResult:
        """Cancel and release a slot, or create a handoff inside the two-hour window."""
        current = _utc_datetime(now)
        with self._sessions() as session, session.begin():
            appointment = session.scalar(
                select(Appointment)
                .where(Appointment.id == appointment_id)
                .with_for_update()
            )
            if appointment is None:
                raise AppointmentNotFoundError(
                    f"Appointment {appointment_id} does not exist"
                )
            if appointment.status != AppointmentStatus.CONFIRMED:
                raise AppointmentStateError(
                    "Only confirmed appointments can be cancelled"
                )

            slot = session.scalar(
                select(Slot).where(Slot.id == appointment.slot_id).with_for_update()
            )
            if slot is None or slot.status != SlotStatus.BOOKED:
                raise AppointmentStateError(
                    "Confirmed appointment does not have a booked slot"
                )

            if slot.start_at - current <= CANCELLATION_CUTOFF:
                handoff = Handoff(
                    session_id=session_id,
                    reason=HandoffReason.USER_REQUEST,
                    summary_masked=(
                        "Appointment cancellation requested within the "
                        "two-hour policy window; staff review required."
                    ),
                )
                session.add(handoff)
                session.flush()
                return CancellationResult(
                    appointment_id=appointment.id,
                    cancelled=False,
                    handoff_id=handoff.id,
                )

            appointment.status = AppointmentStatus.CANCELLED
            appointment.cancelled_at = current
            slot.status = SlotStatus.OPEN
            _clear_hold(slot)
            cancel_pending_reminders(session, appointment.id)
            return CancellationResult(
                appointment_id=appointment.id,
                cancelled=True,
            )

    def _alternatives_for_slot(
        self, slot_id: UUID, now: datetime
    ) -> tuple[SlotAlternative, ...]:
        with self._sessions() as session:
            slot = session.get(Slot, slot_id)
            if slot is None:
                return ()
            return _alternatives(session, slot, now)
