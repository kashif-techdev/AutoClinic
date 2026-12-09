"""Public, staff, and catalog HTTP endpoints."""

import hmac
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, Query, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select

from app.agent.graph import AgentSessionError
from app.api.errors import APIError
from app.api.rate_limit import RateLimiterUnavailable, RequestRateLimiter
from app.api.runtime import ApiRuntime
from app.db.models import (
    Appointment,
    AuditLog,
    Clinic,
    ConversationSession,
    Doctor,
    Handoff,
    HandoffStatus,
    LLMCall,
    Slot,
    Specialty,
)
from app.llm.base import LLMError
from app.safety.identity import VerificationSessionError, VerificationStatus
from app.services.scheduling import SchedulingError

router = APIRouter(prefix="/api")
_CHAT_LIMIT = 30
_AUTH_LIMIT = 10
_RATE_WINDOW_SECONDS = 60
_IDENTITY_TERMS = (
    "book",
    "booking",
    "appointment",
    "reschedule",
    "cancel",
    "my appointments",
    "meri appointment",
    "appointment book",
    "appointment cancel",
)


class ChatRequest(BaseModel):
    """Masked-capable chat request with an optional existing session."""

    model_config = ConfigDict(extra="forbid")

    session_id: UUID | None = None
    message: str = Field(min_length=1, max_length=4000)
    language_hint: Literal["en", "roman_ur"] | None = None

    @field_validator("message")
    @classmethod
    def message_is_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


class VerifyRequest(BaseModel):
    """Development-only phone, date-of-birth, and OTP verification request."""

    model_config = ConfigDict(extra="forbid")

    session_id: UUID
    phone: str = Field(min_length=1, max_length=64)
    dob: date
    otp: str = Field(min_length=1, max_length=32)


class ChatFlags(BaseModel):
    emergency: bool
    handoff: bool
    needs_verification: bool


class ChatResponse(BaseModel):
    session_id: UUID
    reply: str
    quick_replies: list[str]
    flags: ChatFlags


class VerifyResponse(BaseModel):
    status: str
    verified: bool
    attempts_remaining: int
    locked_until: datetime | None


def rate_limit(scope: str, limit: int) -> Callable[[Request], None]:
    """Create a route dependency that applies one Redis fixed-window limit."""

    def enforce(request: Request) -> None:
        client = request.client.host if request.client is not None else "unknown"
        limiter: RequestRateLimiter = request.app.state.rate_limiter
        try:
            allowed = limiter.consume(scope, client, limit, _RATE_WINDOW_SECONDS)
        except RateLimiterUnavailable as exc:
            raise APIError(
                503,
                "rate_limiter_unavailable",
                "Request protection is temporarily unavailable",
            ) from exc
        if not allowed:
            raise APIError(
                429,
                "rate_limit_exceeded",
                "Too many requests; try again shortly",
                headers={"Retry-After": str(_RATE_WINDOW_SECONDS)},
            )

    return enforce


def require_admin(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Require a configured bearer token for every staff endpoint."""
    expected: str | None = request.app.state.admin_token
    if not expected:
        raise APIError(503, "admin_auth_unconfigured", "Admin access is not configured")
    if authorization is None or not authorization.startswith("Bearer "):
        raise APIError(401, "unauthorized", "Valid admin credentials are required")
    provided = authorization.removeprefix("Bearer ").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise APIError(401, "unauthorized", "Valid admin credentials are required")


@router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(rate_limit("chat", _CHAT_LIMIT))],
)
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Handle a bilingual assistant turn and return explicit safety flags."""
    runtime = _runtime(request)
    now = datetime.now(UTC)
    session_id = body.session_id or uuid4()
    preferred_language = body.language_hint or _detect_language(body.message)

    with runtime.sessions() as session, session.begin():
        conversation = session.get(ConversationSession, session_id)
        if conversation is None:
            if body.session_id is not None:
                raise APIError(
                    404, "session_not_found", "Conversation session not found"
                )
            conversation = ConversationSession(
                id=session_id,
                language=preferred_language,
                expires_at=now + timedelta(hours=24),
            )
            session.add(conversation)
        elif conversation.expires_at <= now:
            raise APIError(410, "session_expired", "Conversation session has expired")
        elif body.language_hint is not None:
            conversation.language = body.language_hint
        stored_language = conversation.language

    try:
        turn = runtime.agent.handle_message(session_id, body.message)
    except AgentSessionError as exc:
        raise APIError(
            404, "session_not_found", "Conversation session not found"
        ) from exc
    except SchedulingError as exc:
        raise APIError(
            409, "scheduling_conflict", "That appointment action is unavailable"
        ) from exc
    except LLMError as exc:
        raise APIError(
            502,
            "assistant_unavailable",
            "The assistant is temporarily unavailable",
        ) from exc

    with runtime.sessions() as session:
        conversation = session.get(ConversationSession, session_id)
        if conversation is None:
            raise APIError(404, "session_not_found", "Conversation session not found")
        flags = ChatFlags(
            emergency=conversation.emergency_active,
            handoff=turn.handoff_flag,
            needs_verification=(
                not conversation.verified and _requires_identity(body.message)
            ),
        )

    quick_replies = (
        ["Haan kar dein", "Nahi"]
        if turn.awaiting_confirmation and stored_language == "roman_ur"
        else ["Yes", "No"]
        if turn.awaiting_confirmation
        else []
    )
    return ChatResponse(
        session_id=session_id,
        reply=turn.response,
        quick_replies=quick_replies,
        flags=flags,
    )


@router.post(
    "/auth/verify",
    response_model=VerifyResponse,
    dependencies=[Depends(rate_limit("auth", _AUTH_LIMIT))],
)
def verify_identity(body: VerifyRequest, request: Request) -> VerifyResponse:
    """Verify synthetic identity with the dev-only OTP flow."""
    runtime = _runtime(request)
    identity = runtime.identity
    if identity is None:
        raise APIError(
            503,
            "verification_unavailable",
            "Identity verification is unavailable in this environment",
        )
    try:
        result = identity.verify(body.session_id, body.phone, body.dob, body.otp)
    except VerificationSessionError as exc:
        raise APIError(
            404, "session_not_found", "Conversation session not found"
        ) from exc
    return VerifyResponse(
        status=result.status.value,
        verified=result.status == VerificationStatus.VERIFIED,
        attempts_remaining=result.attempts_remaining,
        locked_until=result.locked_until,
    )


@router.get("/clinics")
def clinics(request: Request) -> list[dict[str, object]]:
    """Return public clinic locations and their local timezone information."""
    runtime = _runtime(request)
    with runtime.sessions() as session:
        rows = session.scalars(select(Clinic).order_by(Clinic.name, Clinic.id)).all()
        return [
            {
                "id": str(clinic.id),
                "name": clinic.name,
                "address": clinic.address,
                "city": clinic.city,
                "phone": clinic.phone,
                "hours": clinic.hours_json,
                "timezone": clinic.timezone,
            }
            for clinic in rows
        ]


@router.get("/doctors")
def doctors(
    request: Request,
    city: str | None = None,
    specialty: str | None = None,
    language: str | None = None,
    limit: int = Query(default=50, ge=1, le=100),
) -> list[dict[str, object]]:
    """Return active synthetic doctors with clinic and specialty details."""
    runtime = _runtime(request)
    statement = (
        select(Doctor, Specialty, Clinic)
        .join(Specialty, Specialty.id == Doctor.specialty_id)
        .join(Clinic, Clinic.id == Doctor.clinic_id)
        .where(Doctor.active.is_(True))
        .order_by(Doctor.name, Doctor.id)
        .limit(limit)
    )
    if city and city.strip():
        statement = statement.where(Clinic.city.ilike(f"%{city.strip()}%"))
    if specialty and specialty.strip():
        statement = statement.where(
            Specialty.name.ilike(f"%{specialty.strip()}%")
            | Specialty.name_ur_roman.ilike(f"%{specialty.strip()}%")
        )
    if language and language.strip():
        statement = statement.where(
            Doctor.languages.contains([language.strip().casefold()])
        )
    with runtime.sessions() as session:
        rows = session.execute(statement).all()
        return [
            {
                "id": str(doctor.id),
                "name": doctor.name,
                "specialty": specialty.name,
                "specialty_ur_roman": specialty.name_ur_roman,
                "clinic_id": str(clinic.id),
                "clinic": clinic.name,
                "city": clinic.city,
                "fee_pkr": doctor.fee_pkr,
                "languages": doctor.languages,
            }
            for doctor, specialty, clinic in rows
        ]


@router.get("/doctors/{doctor_id}/slots")
def doctor_slots(
    doctor_id: UUID,
    request: Request,
    start_at: Annotated[datetime, Query()],
    end_at: Annotated[datetime, Query()],
) -> list[dict[str, object]]:
    """Return available future slots in an explicit timezone-aware range."""
    runtime = _runtime(request)
    if (
        start_at.tzinfo is None
        or start_at.utcoffset() is None
        or end_at.tzinfo is None
        or end_at.utcoffset() is None
        or start_at >= end_at
        or end_at - start_at > timedelta(days=90)
    ):
        raise APIError(
            422,
            "invalid_time_range",
            "Use an ascending aware range of at most 90 days",
        )
    with runtime.sessions() as session:
        doctor = session.get(Doctor, doctor_id)
        if doctor is None or not doctor.active:
            raise APIError(404, "doctor_not_found", "Doctor not found")
        clinic = session.get(Clinic, doctor.clinic_id)
        if clinic is None:
            raise APIError(404, "clinic_not_found", "Clinic not found")
        timezone = clinic.timezone
    slots = runtime.scheduling.get_available_slots(doctor_id, start_at, end_at)
    return [
        {
            "id": str(slot.id),
            "start_at": slot.start_at.isoformat(),
            "end_at": slot.end_at.isoformat(),
            "timezone": timezone,
        }
        for slot in slots
    ]


@router.get(
    "/admin/handoffs",
    dependencies=[Depends(require_admin)],
)
def admin_handoffs(
    request: Request,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, object]]:
    """List staff handoffs without exposing unmasked conversation content."""
    runtime = _runtime(request)
    with runtime.sessions() as session:
        rows = session.scalars(
            select(Handoff)
            .order_by(Handoff.created_at.desc(), Handoff.id)
            .limit(limit)
            .offset(offset)
        ).all()
        return [
            {
                "id": str(item.id),
                "session_id": str(item.session_id) if item.session_id else None,
                "reason": item.reason.value,
                "summary_masked": item.summary_masked,
                "status": item.status.value,
                "created_at": item.created_at,
            }
            for item in rows
        ]


@router.post(
    "/admin/handoffs/{handoff_id}/resolve",
    dependencies=[Depends(require_admin)],
)
def resolve_handoff(handoff_id: UUID, request: Request) -> dict[str, str]:
    """Mark a staff handoff resolved without rewriting its masked summary."""
    runtime = _runtime(request)
    with runtime.sessions() as session, session.begin():
        handoff = session.get(Handoff, handoff_id)
        if handoff is None:
            raise APIError(404, "handoff_not_found", "Handoff not found")
        handoff.status = HandoffStatus.RESOLVED
        return {"id": str(handoff.id), "status": handoff.status.value}


@router.get(
    "/admin/appointments",
    dependencies=[Depends(require_admin)],
)
def admin_appointments(
    request: Request,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, object]]:
    """List appointments using no patient name, phone, or date of birth."""
    runtime = _runtime(request)
    statement = (
        select(Appointment, Slot, Doctor, Clinic)
        .join(Slot, Slot.id == Appointment.slot_id)
        .join(Doctor, Doctor.id == Slot.doctor_id)
        .join(Clinic, Clinic.id == Doctor.clinic_id)
        .order_by(Slot.start_at, Appointment.id)
        .limit(limit)
        .offset(offset)
    )
    with runtime.sessions() as session:
        rows = session.execute(statement).all()
        return [
            {
                "id": str(appointment.id),
                "status": appointment.status.value,
                "doctor": doctor.name,
                "clinic": clinic.name,
                "start_at": slot.start_at,
                "timezone": clinic.timezone,
            }
            for appointment, slot, doctor, clinic in rows
        ]


@router.get(
    "/admin/audit",
    dependencies=[Depends(require_admin)],
)
def admin_audit(
    request: Request,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, object]]:
    """List audit metadata already masked before persistence."""
    runtime = _runtime(request)
    with runtime.sessions() as session:
        rows = session.scalars(
            select(AuditLog)
            .order_by(AuditLog.created_at.desc(), AuditLog.id)
            .limit(limit)
            .offset(offset)
        ).all()
        return [
            {
                "id": str(item.id),
                "session_id": str(item.session_id) if item.session_id else None,
                "actor": item.actor,
                "action": item.action,
                "entity": item.entity,
                "entity_id": str(item.entity_id) if item.entity_id else None,
                "metadata_json_masked": item.metadata_json_masked,
                "created_at": item.created_at,
            }
            for item in rows
        ]


@router.get(
    "/admin/llm-usage",
    dependencies=[Depends(require_admin)],
)
def admin_llm_usage(
    request: Request,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, object]]:
    """List provider, token, latency, cache, and estimated-cost metadata."""
    runtime = _runtime(request)
    with runtime.sessions() as session:
        rows = session.scalars(
            select(LLMCall)
            .order_by(LLMCall.created_at.desc(), LLMCall.id)
            .limit(limit)
            .offset(offset)
        ).all()
        return [
            {
                "id": str(item.id),
                "role": item.role,
                "provider": item.provider,
                "model": item.model,
                "input_tokens": item.input_tokens,
                "output_tokens": item.output_tokens,
                "latency_ms": item.latency_ms,
                "cached": item.cached,
                "error_code": item.error_code,
                "estimated_cost_usd": (
                    str(item.est_cost_usd) if item.est_cost_usd is not None else None
                ),
                "created_at": item.created_at,
            }
            for item in rows
        ]


def _runtime(request: Request) -> ApiRuntime:
    get_runtime: Callable[[], ApiRuntime] = request.app.state.get_runtime
    return get_runtime()


def _detect_language(message: str) -> Literal["en", "roman_ur"]:
    markers = {"hai", "kya", "mujhe", "aap", "karna", "chahiye", "nahi", "nahin"}
    words = set(re.findall(r"[a-z]+", message.casefold()))
    return "roman_ur" if words & markers else "en"


def _requires_identity(message: str) -> bool:
    normalized = message.casefold()
    return any(term in normalized for term in _IDENTITY_TERMS)
