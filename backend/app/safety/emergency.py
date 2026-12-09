"""Rule-first emergency detection and session-level booking barriers."""

import json
import re
import unicodedata
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal, Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import (
    ConversationSession,
    Handoff,
    HandoffReason,
    HandoffStatus,
)
from app.safety.pii import mask_pii

MIN_CLASSIFIER_CONFIDENCE = 0.7
_SAFE_ACKNOWLEDGEMENTS = (
    re.compile(r"\b(?:i am|i'm|im)\s+(?:safe|okay|ok)\b"),
    re.compile(r"\bsafe now\b"),
    re.compile(
        r"\b(?:main|mein)\s+(?:abhi\s+)?(?:mehfooz|safe|theek)\s+"
        r"(?:hoon|hun|hon)\b"
    ),
)
_UNSAFE_ACKNOWLEDGEMENT = re.compile(
    r"\b(?:not|never|unsafe)\s+safe\b|\b(?:safe|mehfooz)\s+(?:nahi|nahin)\b"
)


def _load_emergency_rules() -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    content = (
        files("app.safety.data")
        .joinpath("emergency_rules.json")
        .read_text(encoding="utf-8")
    )
    raw: object = json.loads(content)
    if not isinstance(raw, dict):
        raise RuntimeError("Emergency rule data must be a JSON object")

    rules: dict[str, tuple[str, ...]] = {}
    hints: tuple[str, ...] | None = None
    for category, values in raw.items():
        if (
            not isinstance(category, str)
            or not isinstance(values, list)
            or not all(isinstance(value, str) and value for value in values)
        ):
            raise RuntimeError("Emergency rules must map names to string lists")
        if category == "classifier_hints":
            hints = tuple(values)
        else:
            rules[category] = tuple(values)
    if not rules or hints is None:
        raise RuntimeError("Emergency rule data is missing rules or classifier hints")
    return rules, hints


EMERGENCY_RULES, CLASSIFIER_HINTS = _load_emergency_rules()


@dataclass(frozen=True)
class ClassifierVerdict:
    """Structured emergency-classifier result."""

    is_emergency: bool
    confidence: float
    reason: str


class EmergencyClassifier(Protocol):
    """Classifier interface implemented by the later LLM adapter."""

    def classify(self, message: str) -> ClassifierVerdict:
        """Return a structured emergency assessment for possibly urgent text."""


@dataclass(frozen=True)
class EmergencyAssessment:
    """Result of rule-first emergency detection."""

    is_emergency: bool
    confidence: float
    reason: str | None
    source: Literal["rules", "classifier", "none"]


@dataclass(frozen=True)
class EmergencyFlowResult:
    """Emergency response and booking-block state for a conversation."""

    emergency_detected: bool
    continue_booking: bool
    response: str | None
    handoff_id: UUID | None
    acknowledged_safe: bool = False


class EmergencySessionError(Exception):
    """Raised when an emergency flow references a missing or expired session."""


def _normalise_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _contains_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


class EmergencyDetector:
    """Check extendable bilingual rules before consulting an injected classifier."""

    def __init__(self, classifier: EmergencyClassifier) -> None:
        self._classifier = classifier

    def detect(self, message: str) -> EmergencyAssessment:
        """Return status, treating low-confidence classifier output as urgent."""
        normalized = _normalise_text(message)
        for category, phrases in EMERGENCY_RULES.items():
            if any(_contains_phrase(normalized, phrase) for phrase in phrases):
                return EmergencyAssessment(True, 1.0, category, "rules")

        if not any(_contains_phrase(normalized, hint) for hint in CLASSIFIER_HINTS):
            return EmergencyAssessment(False, 1.0, None, "none")

        verdict = self._classifier.classify(mask_pii(message))
        if not 0.0 <= verdict.confidence <= 1.0:
            raise ValueError("Emergency classifier confidence must be between 0 and 1")
        if verdict.is_emergency or verdict.confidence < MIN_CLASSIFIER_CONFIDENCE:
            return EmergencyAssessment(
                True, verdict.confidence, verdict.reason, "classifier"
            )
        return EmergencyAssessment(
            False, verdict.confidence, verdict.reason, "classifier"
        )


def acknowledges_safety(message: str) -> bool:
    """Recognize explicit English or Roman Urdu statements that the user is safe."""
    normalized = _normalise_text(message)
    if _UNSAFE_ACKNOWLEDGEMENT.search(normalized):
        return False
    return any(pattern.search(normalized) for pattern in _SAFE_ACKNOWLEDGEMENTS)


def emergency_response(
    language: str, locale: str, emergency_numbers: dict[str, str]
) -> str:
    """Build urgent-care guidance without diagnosis or treatment advice."""
    parts = locale.casefold().replace("-", "_").split("_")
    number = next(
        (
            emergency_numbers[part]
            for part in reversed(parts)
            if part in emergency_numbers
        ),
        emergency_numbers.get("default", "your local emergency number"),
    )
    if language.casefold() in {"roman_ur", "ur", "ur-pk"}:
        return (
            f"Abhi {number} par call karein ya qareebi emergency room jayen. "
            "Appointment ka intezar na karein. Jab aap mehfooz hon to batayen."
        )
    return (
        f"Call {number} or go to the nearest emergency room now. "
        "Do not wait for an appointment. Reply when you are safe."
    )


class EmergencySafetyService:
    """Persist emergency handoffs and block booking until an explicit safe reply."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        detector: EmergencyDetector,
        emergency_numbers: dict[str, str],
    ) -> None:
        self._sessions = sessions
        self._detector = detector
        self._emergency_numbers = emergency_numbers

    def evaluate_message(
        self, session_id: UUID, message: str, language: str, locale: str
    ) -> EmergencyFlowResult:
        """Run emergency detection first, persist its handoff, and gate booking."""
        assessment = self._detector.detect(message)
        with self._sessions() as session, session.begin():
            conversation = session.scalar(
                select(ConversationSession)
                .where(ConversationSession.id == session_id)
                .with_for_update()
            )
            if conversation is None:
                raise EmergencySessionError("Conversation session does not exist")

            if assessment.is_emergency:
                conversation.emergency_active = True
                handoff_id = self._ensure_open_handoff(session, session_id)
                return EmergencyFlowResult(
                    emergency_detected=True,
                    continue_booking=False,
                    response=emergency_response(
                        language, locale, self._emergency_numbers
                    ),
                    handoff_id=handoff_id,
                )

            if conversation.emergency_active:
                if acknowledges_safety(message):
                    conversation.emergency_active = False
                    return EmergencyFlowResult(
                        emergency_detected=False,
                        continue_booking=True,
                        response=None,
                        handoff_id=None,
                        acknowledged_safe=True,
                    )
                handoff_id = self._ensure_open_handoff(session, session_id)
                return EmergencyFlowResult(
                    emergency_detected=False,
                    continue_booking=False,
                    response=emergency_response(
                        language, locale, self._emergency_numbers
                    ),
                    handoff_id=handoff_id,
                )

            return EmergencyFlowResult(False, True, None, None)

    @staticmethod
    def _ensure_open_handoff(session: Session, session_id: UUID) -> UUID:
        existing_id = session.scalar(
            select(Handoff.id)
            .where(
                Handoff.session_id == session_id,
                Handoff.reason == HandoffReason.EMERGENCY,
                Handoff.status == HandoffStatus.OPEN,
            )
            .order_by(Handoff.created_at.desc())
            .limit(1)
        )
        if existing_id is not None:
            return existing_id

        handoff = Handoff(
            session_id=session_id,
            reason=HandoffReason.EMERGENCY,
            summary_masked=(
                "Possible emergency detected; urgent-care guidance provided."
            ),
        )
        session.add(handoff)
        session.flush()
        return handoff.id
