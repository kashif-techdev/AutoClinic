"""Demo identity verification using hashed phones and persistent rate limits."""

import hashlib
import hmac
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import Enum
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import ConversationSession, Patient
from app.safety.pii import hash_phone

MAX_VERIFICATION_ATTEMPTS = 5
VERIFICATION_LOCK_DURATION = timedelta(minutes=15)


class VerificationStatus(str, Enum):
    """Outcome of a demo identity-verification attempt."""

    VERIFIED = "verified"
    INVALID = "invalid"
    LOCKED = "locked"


@dataclass(frozen=True)
class VerificationResult:
    """Privacy-safe verification outcome without echoing submitted identifiers."""

    status: VerificationStatus
    patient_id: UUID | None
    attempts_remaining: int
    locked_until: datetime | None


class VerificationSessionError(Exception):
    """Raised when identity verification uses a missing or expired session."""


def _legacy_exact_phone_hash(phone: str, key: str) -> str:
    """Match synthetic rows created before phone hashing canonicalization."""
    return hmac.new(
        key.encode("utf-8"), phone.encode("utf-8"), hashlib.sha256
    ).hexdigest()


class IdentityVerificationService:
    """Verify synthetic patients with a dev-only OTP and row-locked throttling."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *,
        environment: str,
        phone_hash_key: str,
        mock_otp: str | None,
    ) -> None:
        if environment != "dev":
            raise RuntimeError("Demo identity verification is only available in dev")
        if not phone_hash_key:
            raise ValueError("PHONE_HASH_KEY must not be empty")
        if not mock_otp:
            raise ValueError("MOCK_OTP is required in dev")
        self._sessions = sessions
        self._phone_hash_key = phone_hash_key
        self._mock_otp = mock_otp

    @property
    def demo_otp(self) -> str:
        """Return the fixed code for an explicitly labelled development UI."""
        return self._mock_otp

    def verify(
        self,
        session_id: UUID,
        phone: str,
        dob: date,
        otp: str,
        *,
        now: datetime | None = None,
    ) -> VerificationResult:
        """Verify phone hash, DOB, and dev OTP; persist attempts under a row lock."""
        current = now or datetime.now(UTC)
        if current.tzinfo is None or current.utcoffset() is None:
            raise ValueError("Verification timestamps must be timezone-aware")
        current = current.astimezone(UTC)
        try:
            phone_digests = {
                hash_phone(phone, self._phone_hash_key),
                _legacy_exact_phone_hash(phone, self._phone_hash_key),
            }
        except ValueError:
            phone_digests = set()

        with self._sessions() as session, session.begin():
            conversation = session.scalar(
                select(ConversationSession)
                .where(ConversationSession.id == session_id)
                .with_for_update()
            )
            if conversation is None:
                raise VerificationSessionError("Conversation session does not exist")
            if conversation.expires_at <= current:
                raise VerificationSessionError("Conversation session has expired")
            if conversation.verified and conversation.patient_id is not None:
                return VerificationResult(
                    VerificationStatus.VERIFIED,
                    conversation.patient_id,
                    MAX_VERIFICATION_ATTEMPTS,
                    None,
                )
            if conversation.verified:
                conversation.verified = False
            if (
                conversation.verification_locked_until is not None
                and conversation.verification_locked_until > current
            ):
                return VerificationResult(
                    VerificationStatus.LOCKED,
                    None,
                    0,
                    conversation.verification_locked_until,
                )

            if conversation.verification_locked_until is not None:
                conversation.verification_attempts = 0
                conversation.verification_locked_until = None

            patient = (
                session.scalar(
                    select(Patient).where(
                        Patient.phone_hash.in_(phone_digests),
                        Patient.dob == dob,
                    )
                )
                if phone_digests
                else None
            )
            valid_otp = hmac.compare_digest(otp, self._mock_otp)
            if patient is None or not valid_otp:
                conversation.verification_attempts += 1
                if conversation.verification_attempts >= MAX_VERIFICATION_ATTEMPTS:
                    conversation.verification_locked_until = (
                        current + VERIFICATION_LOCK_DURATION
                    )
                    return VerificationResult(
                        VerificationStatus.LOCKED,
                        None,
                        0,
                        conversation.verification_locked_until,
                    )
                return VerificationResult(
                    VerificationStatus.INVALID,
                    None,
                    MAX_VERIFICATION_ATTEMPTS - conversation.verification_attempts,
                    None,
                )

            conversation.patient_id = patient.id
            conversation.verified = True
            conversation.verification_attempts = 0
            conversation.verification_locked_until = None
            return VerificationResult(
                VerificationStatus.VERIFIED,
                patient.id,
                MAX_VERIFICATION_ATTEMPTS,
                None,
            )
