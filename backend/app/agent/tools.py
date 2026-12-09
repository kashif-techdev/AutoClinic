"""Pydantic-validated tools backed by scheduling, identity, and clinic services."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Protocol
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, model_validator
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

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
)
from app.reminders.planning import ReminderAppointmentError
from app.reminders.service import NotificationDeliveryError
from app.safety.identity import IdentityVerificationService
from app.services.scheduling import (
    CancellationResult,
    SchedulingService,
    SlotUnavailableError,
)

logger = logging.getLogger(__name__)


class ToolArguments(BaseModel):
    """Reject extra model-supplied arguments, including forged gate fields."""

    model_config = ConfigDict(extra="forbid")


class SearchDoctorsArgs(ToolArguments):
    """Optional explicit doctor directory filters."""

    specialty: str | None = None
    name: str | None = None
    city: str | None = None
    language: str | None = None


class GetSlotsArgs(ToolArguments):
    """Time range for a doctor's current availability."""

    doctor_id: UUID
    start_at: datetime
    end_at: datetime

    @model_validator(mode="after")
    def validate_time_range(self) -> "GetSlotsArgs":
        if (
            self.start_at.tzinfo is None
            or self.start_at.utcoffset() is None
            or self.end_at.tzinfo is None
            or self.end_at.utcoffset() is None
            or self.start_at >= self.end_at
        ):
            raise ValueError("Slot range must use aware datetimes in ascending order")
        return self


class HoldSlotArgs(ToolArguments):
    """Slot to hold after explicit user approval."""

    slot_id: UUID


class BookAppointmentArgs(ToolArguments):
    """Slot to book for the verified session patient."""

    slot_id: UUID


class RescheduleAppointmentArgs(ToolArguments):
    """Appointment and requested replacement slot."""

    appointment_id: UUID
    new_slot_id: UUID


class CancelAppointmentArgs(ToolArguments):
    """Appointment to cancel after explicit user approval."""

    appointment_id: UUID


class GetMyAppointmentsArgs(ToolArguments):
    """No model-supplied arguments are needed to list a verified patient's visits."""


class ClinicInfoArgs(ToolArguments):
    """Query for public clinic information."""

    query: str


class CreateHandoffArgs(ToolArguments):
    """Reason staff assistance is needed."""

    reason: HandoffReason


class VerifyPatientArgs(ToolArguments):
    """Synthetic identity verification details."""

    phone: str
    dob: date
    otp: str


class ClinicInfoRetriever(Protocol):
    """Interface implemented by the RAG retriever in the next project phase."""

    def retrieve(
        self, query: str, language: str
    ) -> Sequence[Mapping[str, object]]:
        """Return ranked clinic information with source titles and scores."""


class BookingConfirmationSender(Protocol):
    """Send an immediate confirmation after a booking is committed."""

    def send_booking_confirmation(self, appointment_id: UUID) -> None:
        """Send a patient-independent confirmation for the appointment."""


@dataclass(frozen=True)
class ToolContext:
    """Trusted graph-owned authorization; never constructed from model arguments."""

    session_id: UUID
    patient_id: UUID | None
    verified: bool
    confirmed: bool
    language: str


class AgentToolError(RuntimeError):
    """A safe, machine-readable tool error for the agent loop."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class ConfirmationRequired(AgentToolError):
    """A mutating appointment tool was called without graph confirmation."""

    def __init__(self) -> None:
        super().__init__(
            "A clear user confirmation is required before this write",
            code="confirmation_required",
        )


_TOOL_DEFINITIONS: dict[str, tuple[type[ToolArguments], str, bool]] = {
    "search_doctors": (
        SearchDoctorsArgs,
        "Search active doctors by explicitly stated specialty, name, city, "
        "or language.",
        False,
    ),
    "get_slots": (
        GetSlotsArgs,
        "List available future slots for one doctor and time range.",
        False,
    ),
    "hold_slot": (
        HoldSlotArgs,
        "Temporarily hold one available slot after the user confirms.",
        True,
    ),
    "book_appointment": (
        BookAppointmentArgs,
        "Book one slot for the already verified patient after confirmation.",
        True,
    ),
    "reschedule_appointment": (
        RescheduleAppointmentArgs,
        "Move a verified patient's confirmed appointment after confirmation.",
        True,
    ),
    "cancel_appointment": (
        CancelAppointmentArgs,
        "Cancel a verified patient's appointment after confirmation.",
        True,
    ),
    "get_my_appointments": (
        GetMyAppointmentsArgs,
        "List appointments for the verified patient in this conversation.",
        False,
    ),
    "get_clinic_info": (
        ClinicInfoArgs,
        "Retrieve clinic information with source citations.",
        False,
    ),
    "create_handoff": (
        CreateHandoffArgs,
        "Request clinic staff follow-up using a generic masked summary.",
        False,
    ),
    "verify_patient": (
        VerifyPatientArgs,
        "Verify a synthetic patient using phone, date of birth, and dev OTP.",
        False,
    ),
}


class ToolRegistry:
    """Validate model tool calls and enforce session, identity, and consent rules."""

    def __init__(
        self,
        scheduling: SchedulingService,
        sessions: sessionmaker[Session],
        identity: IdentityVerificationService | None,
        clinic_info: ClinicInfoRetriever | None = None,
        confirmation_sender: BookingConfirmationSender | None = None,
    ) -> None:
        self._scheduling = scheduling
        self._sessions = sessions
        self._identity = identity
        self._clinic_info = clinic_info
        self._confirmation_sender = confirmation_sender

    @staticmethod
    def model_tools() -> list[dict[str, object]]:
        """Return provider-neutral function declarations for the model."""
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": schema.model_json_schema(),
                },
            }
            for name, (schema, description, _) in _TOOL_DEFINITIONS.items()
            if name != "verify_patient"
        ]

    def context(
        self,
        session_id: UUID,
        *,
        confirmed: bool = False,
        language: str = "en",
    ) -> ToolContext:
        """Build authorization context from the database, never from model output."""
        with self._sessions() as session:
            conversation = session.get(ConversationSession, session_id)
            if conversation is None:
                raise AgentToolError(
                    "Conversation session does not exist", code="session_missing"
                )
            return ToolContext(
                session_id=session_id,
                patient_id=conversation.patient_id,
                verified=conversation.verified,
                confirmed=confirmed,
                language=language,
            )

    def execute(
        self,
        name: str,
        arguments: Mapping[str, object],
        context: ToolContext,
    ) -> dict[str, object]:
        """Validate one tool request and dispatch it with trusted graph context."""
        definition = _TOOL_DEFINITIONS.get(name)
        if definition is None:
            raise AgentToolError("Unknown tool", code="unknown_tool")
        if name == "verify_patient":
            raise AgentToolError(
                "Identity verification must be initiated by the application",
                code="application_only",
            )
        _, _, requires_confirmation = definition
        if requires_confirmation and not context.confirmed:
            raise ConfirmationRequired()
        if name == "search_doctors":
            return self.search_doctors(
                SearchDoctorsArgs.model_validate(dict(arguments)), context
            )
        if name == "get_slots":
            return self.get_slots(GetSlotsArgs.model_validate(dict(arguments)), context)
        if name == "hold_slot":
            return self.hold_slot(HoldSlotArgs.model_validate(dict(arguments)), context)
        if name == "book_appointment":
            return self.book_appointment(
                BookAppointmentArgs.model_validate(dict(arguments)), context
            )
        if name == "reschedule_appointment":
            return self.reschedule_appointment(
                RescheduleAppointmentArgs.model_validate(dict(arguments)), context
            )
        if name == "cancel_appointment":
            return self.cancel_appointment(
                CancelAppointmentArgs.model_validate(dict(arguments)), context
            )
        if name == "get_my_appointments":
            return self.get_my_appointments(
                GetMyAppointmentsArgs.model_validate(dict(arguments)), context
            )
        if name == "get_clinic_info":
            return self.get_clinic_info(
                ClinicInfoArgs.model_validate(dict(arguments)), context
            )
        if name == "create_handoff":
            return self.create_handoff(
                CreateHandoffArgs.model_validate(dict(arguments)), context
            )
        raise AgentToolError("Unknown tool", code="unknown_tool")

    def preview_action(
        self,
        name: str,
        arguments: Mapping[str, object],
        context: ToolContext,
    ) -> str:
        """Build the exact appointment summary used by the confirmation interrupt."""
        definition = _TOOL_DEFINITIONS.get(name)
        if definition is None or not definition[2]:
            raise AgentToolError(
                "Tool is not a confirmable action", code="not_writable"
            )

        if name == "book_appointment":
            book_args = BookAppointmentArgs.model_validate(dict(arguments))
            self._require_verified_patient(context)
            slot_id = book_args.slot_id
            action = "book"
        elif name == "hold_slot":
            hold_args = HoldSlotArgs.model_validate(dict(arguments))
            slot_id = hold_args.slot_id
            action = "hold"
        elif name == "reschedule_appointment":
            reschedule_args = RescheduleAppointmentArgs.model_validate(
                dict(arguments)
            )
            self._require_verified_patient(context)
            self._require_owned_appointment(context, reschedule_args.appointment_id)
            slot_id = reschedule_args.new_slot_id
            action = "move your appointment"
        elif name == "cancel_appointment":
            cancel_args = CancelAppointmentArgs.model_validate(dict(arguments))
            self._require_verified_patient(context)
            appointment = self._require_owned_appointment(
                context, cancel_args.appointment_id
            )
            slot_id = appointment.slot_id
            action = "cancel"
        else:
            raise AgentToolError(
                "Tool is not a confirmable action", code="not_writable"
            )
        doctor_name, clinic_name, fee, local_start = self._slot_details(
            slot_id,
            context.session_id,
            allow_booked=action == "cancel",
        )
        fee_text = f", fee PKR {fee:,}" if action != "cancel" else ""
        return (
            f"Confirm to {action} with {doctor_name} at {clinic_name} on "
            f"{local_start}{fee_text}? Reply yes or no."
        )

    def search_doctors(
        self, args: SearchDoctorsArgs, context: ToolContext
    ) -> dict[str, object]:
        """Search active doctors using only explicit directory filters."""
        doctors = self._scheduling.search_doctors(
            specialty=args.specialty,
            name=args.name,
            city=args.city,
            language=args.language,
        )
        return {
            "doctors": [
                {
                    "id": str(doctor.id),
                    "name": doctor.name,
                    "specialty_id": str(doctor.specialty_id),
                    "clinic_id": str(doctor.clinic_id),
                    "fee_pkr": doctor.fee_pkr,
                    "languages": doctor.languages,
                }
                for doctor in doctors[:20]
            ]
        }

    def get_slots(self, args: GetSlotsArgs, context: ToolContext) -> dict[str, object]:
        """Return available slots without reserving them."""
        slots = self._scheduling.get_available_slots(
            args.doctor_id, args.start_at, args.end_at
        )
        return {
            "slots": [
                {
                    "id": str(slot.id),
                    "start_at": slot.start_at.isoformat(),
                    "end_at": slot.end_at.isoformat(),
                }
                for slot in slots[:30]
            ]
        }

    def hold_slot(self, args: HoldSlotArgs, context: ToolContext) -> dict[str, object]:
        """Hold an available slot only after graph-injected user confirmation."""
        self._require_confirmation(context)
        slot = self._scheduling.hold_slot(args.slot_id, context.session_id)
        return {"slot_id": str(slot.id), "status": slot.status.value}

    def book_appointment(
        self, args: BookAppointmentArgs, context: ToolContext
    ) -> dict[str, object]:
        """Book for the verified patient only after graph-injected confirmation."""
        self._require_confirmation(context)
        patient_id = self._require_verified_patient(context)
        appointment = self._scheduling.book_appointment(
            patient_id,
            args.slot_id,
            session_id=context.session_id,
        )
        confirmation_delivery = "not_configured"
        if self._confirmation_sender is not None:
            try:
                self._confirmation_sender.send_booking_confirmation(appointment.id)
            except (
                NotificationDeliveryError,
                ReminderAppointmentError,
                SQLAlchemyError,
            ) as exc:
                logger.warning(
                    "Appointment %s was booked but confirmation delivery failed "
                    "(%s)",
                    appointment.id,
                    type(exc).__name__,
                )
                confirmation_delivery = "failed"
            else:
                confirmation_delivery = "sent"
        return {
            "appointment_id": str(appointment.id),
            "slot_id": str(appointment.slot_id),
            "status": appointment.status.value,
            "confirmation_delivery": confirmation_delivery,
        }

    def reschedule_appointment(
        self, args: RescheduleAppointmentArgs, context: ToolContext
    ) -> dict[str, object]:
        """Reschedule only the verified patient's appointment after confirmation."""
        self._require_confirmation(context)
        self._require_owned_appointment(context, args.appointment_id)
        appointment = self._scheduling.reschedule_appointment(
            args.appointment_id,
            args.new_slot_id,
            session_id=context.session_id,
        )
        return {
            "appointment_id": str(appointment.id),
            "slot_id": str(appointment.slot_id),
            "status": appointment.status.value,
        }

    def cancel_appointment(
        self, args: CancelAppointmentArgs, context: ToolContext
    ) -> dict[str, object]:
        """Cancel only the verified patient's appointment after confirmation."""
        self._require_confirmation(context)
        self._require_owned_appointment(context, args.appointment_id)
        result: CancellationResult = self._scheduling.cancel_appointment(
            args.appointment_id,
            session_id=context.session_id,
        )
        return {
            "appointment_id": str(result.appointment_id),
            "cancelled": result.cancelled,
            "handoff_id": str(result.handoff_id) if result.handoff_id else None,
        }

    def get_my_appointments(
        self, args: GetMyAppointmentsArgs, context: ToolContext
    ) -> dict[str, object]:
        """List confirmed appointments only after verifying the current session."""
        patient_id = self._require_verified_patient(context)
        statement = (
            select(Appointment, Slot, Doctor, Clinic)
            .join(Slot, Slot.id == Appointment.slot_id)
            .join(Doctor, Doctor.id == Slot.doctor_id)
            .join(Clinic, Clinic.id == Doctor.clinic_id)
            .where(
                Appointment.patient_id == patient_id,
                Appointment.status == AppointmentStatus.CONFIRMED,
            )
            .order_by(Slot.start_at, Appointment.id)
        )
        with self._sessions() as session:
            rows = session.execute(statement).all()
            return {
                "appointments": [
                    {
                        "appointment_id": str(appointment.id),
                        "doctor": doctor.name,
                        "clinic": clinic.name,
                        "start_at": slot.start_at.isoformat(),
                        "fee_pkr": doctor.fee_pkr,
                    }
                    for appointment, slot, doctor, clinic in rows
                ]
            }

    def get_clinic_info(
        self, args: ClinicInfoArgs, context: ToolContext
    ) -> dict[str, object]:
        """Retrieve public clinic information or create a masked knowledge handoff."""
        results = (
            self._clinic_info.retrieve(args.query, context.language)
            if self._clinic_info is not None
            else ()
        )
        if results and results[0].get("handoff_required") is not True:
            return {"documents": [dict(result) for result in results]}
        handoff = self._create_handoff(context.session_id, HandoffReason.KB_MISS)
        return {
            "handoff_id": str(handoff),
            "message": _localized_handoff(context.language),
        }

    def create_handoff(
        self, args: CreateHandoffArgs, context: ToolContext
    ) -> dict[str, object]:
        """Create a staff handoff with a generic, non-user-supplied summary."""
        handoff_id = self._create_handoff(context.session_id, args.reason)
        return {"handoff_id": str(handoff_id), "status": "open"}

    def verify_patient(
        self, args: VerifyPatientArgs, context: ToolContext
    ) -> dict[str, object]:
        """Verify synthetic identity; submitted identifiers are never echoed."""
        if self._identity is None:
            raise AgentToolError(
                "Identity verification is unavailable",
                code="verification_unavailable",
            )
        result = self._identity.verify(
            context.session_id,
            args.phone,
            args.dob,
            args.otp,
        )
        return {
            "status": result.status.value,
            "attempts_remaining": result.attempts_remaining,
            "patient_id": str(result.patient_id) if result.patient_id else None,
        }

    def _create_handoff(self, session_id: UUID, reason: HandoffReason) -> UUID:
        summaries = {
            HandoffReason.EMERGENCY: (
                "Urgent assistance requested; staff review required."
            ),
            HandoffReason.CLINICAL: (
                "Clinical question received; staff response requested."
            ),
            HandoffReason.AMBIGUOUS: "Conversation needs staff assistance.",
            HandoffReason.USER_REQUEST: "User requested clinic staff assistance.",
            HandoffReason.KB_MISS: (
                "Clinic information was not found in the knowledge base."
            ),
        }
        with self._sessions() as session, session.begin():
            handoff = Handoff(
                session_id=session_id,
                reason=reason,
                summary_masked=summaries[reason],
            )
            session.add(handoff)
            session.flush()
            return handoff.id

    def _require_verified_patient(self, context: ToolContext) -> UUID:
        with self._sessions() as session:
            conversation = session.get(ConversationSession, context.session_id)
            if (
                conversation is None
                or not conversation.verified
                or conversation.patient_id is None
            ):
                raise AgentToolError(
                    "Identity verification is required", code="verification_required"
                )
            return conversation.patient_id

    def _require_owned_appointment(
        self, context: ToolContext, appointment_id: UUID
    ) -> Appointment:
        patient_id = self._require_verified_patient(context)
        with self._sessions() as session:
            appointment = session.scalar(
                select(Appointment).where(
                    Appointment.id == appointment_id,
                    Appointment.patient_id == patient_id,
                    Appointment.status == AppointmentStatus.CONFIRMED,
                )
            )
            if appointment is None:
                raise AgentToolError(
                    "Confirmed appointment was not found for this patient",
                    code="appointment_not_found",
                )
            session.expunge(appointment)
            return appointment

    def _slot_details(
        self, slot_id: UUID, session_id: UUID, *, allow_booked: bool = False
    ) -> tuple[str, str, int, str]:
        with self._sessions() as session:
            row = session.execute(
                select(Slot, Doctor, Clinic)
                .join(Doctor, Doctor.id == Slot.doctor_id)
                .join(Clinic, Clinic.id == Doctor.clinic_id)
                .where(Slot.id == slot_id)
            ).one_or_none()
            if row is None:
                raise AgentToolError("Slot was not found", code="slot_not_found")
            slot, doctor, clinic = row
            now = datetime.now(UTC)
            if (
                slot.start_at <= now
                or slot.status
                not in (
                    {SlotStatus.OPEN, SlotStatus.HELD, SlotStatus.BOOKED}
                    if allow_booked
                    else {SlotStatus.OPEN, SlotStatus.HELD}
                )
                or (
                    slot.status == SlotStatus.HELD
                    and slot.held_until is not None
                    and slot.held_until > now
                    and slot.held_by_session_id != session_id
                )
            ):
                raise SlotUnavailableError("Slot is no longer available")
            local_start = slot.start_at.astimezone(
                ZoneInfo(clinic.timezone)
            ).strftime("%A, %d %B %Y at %I:%M %p")
            return doctor.name, clinic.name, doctor.fee_pkr, local_start

    @staticmethod
    def _require_confirmation(context: ToolContext) -> None:
        if not context.confirmed:
            raise ConfirmationRequired()


def _localized_handoff(language: str) -> str:
    if language == "roman_ur":
        return "Yeh maloomat nahi mili. Main clinic staff se rabta karwa raha hoon."
    return (
        "I couldn't find that clinic information, so I've asked clinic staff to help."
    )
