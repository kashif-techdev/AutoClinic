"""Clinical-input routing and medical-output safety checks."""

import re
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AuditLog, Handoff, HandoffReason
from app.safety.pii import mask_pii

MIN_OUTPUT_CLASSIFIER_CONFIDENCE = 0.7
_CLINICAL_INPUT_TERMS = (
    "symptom",
    "diagnosis",
    "diagnose",
    "medicine",
    "medication",
    "dosage",
    "dose",
    "treatment",
    "cure",
    "side effect",
    "test result",
    "blood test",
    "what is wrong with me",
    "what do my results mean",
    "pain",
    "fever",
    "cough",
    "rash",
    "vomiting",
    "bukhar",
    "khansi",
    "dard",
    "dawai",
    "dawa",
    "ilaj",
    "nuskha",
    "test report",
    "meri tabiyat",
    "mujhe kya bimari",
    "mujhe konsi dawa",
    "kya mujhe bukhar",
    "tashkhees",
)
_OUTPUT_RULES = (
    (
        "diagnosis",
        re.compile(
            r"\b(?:you have|you likely have|you might have|this is|"
            r"aapko)\s+(?:a |an )?(?:diabetes|infection|cancer|pneumonia|"
            r"asthma|depression|migraine|high blood pressure)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "medication_advice",
        re.compile(
            r"\b(?:take|use|start|stop|increase|decrease)\s+"
            r"(?:this |the )?(?:medicine|medication|drug|tablet|pill|"
            r"ibuprofen|paracetamol|antibiotic)\b|\b\d+(?:\.\d+)?\s*"
            r"(?:mg|mcg|ml|tablets?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "test_result_interpretation",
        re.compile(
            r"\b(?:your|this)\s+(?:test|blood test|lab)\s+results?\s+"
            r"(?:show|mean|indicate|suggest)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "roman_urdu_medical_advice",
        re.compile(
            r"\b(?:aapko|tumhein)\s+(?:diabetes|infection|asthma|"
            r"bukhar|migraine)\s+hai\b|\b(?:dawa|dawai)\s+"
            r"(?:lo|lein|lena)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class OutputClassifierVerdict:
    """Structured result from an injected output-safety classifier."""

    is_violation: bool
    confidence: float
    reason: str


class OutputSafetyClassifier(Protocol):
    """Classifier interface for the later low-cost LLM safety check."""

    def classify_output(self, text: str) -> OutputClassifierVerdict:
        """Check output for diagnosis, treatment, dosage, or result interpretation."""


@dataclass(frozen=True)
class ScopeDecision:
    """Input-routing result for clinical questions."""

    allowed: bool
    response: str | None = None
    handoff_id: UUID | None = None


@dataclass(frozen=True)
class GuardedOutput:
    """Output after rule and classifier safety checks."""

    text: str
    replaced: bool
    reason: str | None = None


def is_clinical_question(text: str) -> bool:
    """Return whether text contains a supported English or Roman Urdu clinical cue."""
    normalized = text.casefold()
    return any(term in normalized for term in _CLINICAL_INPUT_TERMS)


def _find_output_violation(text: str) -> str | None:
    for reason, pattern in _OUTPUT_RULES:
        if pattern.search(text):
            return reason
    return None


def _clinical_response(language: str) -> str:
    if language.casefold() in {"roman_ur", "ur", "ur-pk"}:
        return (
            "Main medical sawalat par mashwara nahi de sakta/sakti. "
            "Main aapka sawal clinic staff tak pohancha raha/rahi hoon."
        )
    return (
        "I can't advise on medical questions. I've passed your question "
        "to clinic staff."
    )


def _safe_fallback(language: str) -> str:
    if language.casefold() in {"roman_ur", "ur", "ur-pk"}:
        return (
            "Main tashkhees, dawa ya test results par mashwara nahi de sakta/sakti. "
            "Barah-e-karam clinic staff se rabta karein."
        )
    return (
        "I can't provide a diagnosis, treatment advice, or interpret test results. "
        "Please contact clinic staff."
    )


def conversation_disclaimer(language: str) -> str:
    """Return the required opening notice in English or Roman Urdu."""
    if language.casefold() in {"roman_ur", "ur", "ur-pk"}:
        return (
            "Main automated assistant hoon, doctor nahi. Main clinic maloomat "
            "aur appointments mein madad kar sakta/sakti hoon."
        )
    return (
        "I'm an automated assistant, not a doctor. I can help with clinic "
        "information and appointments."
    )


class ScopeGuard:
    """Route clinical questions and replace unsafe output with a safe fallback."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        classifier: OutputSafetyClassifier,
    ) -> None:
        self._sessions = sessions
        self._classifier = classifier

    def handle_input(
        self, session_id: UUID, message: str, language: str
    ) -> ScopeDecision:
        """Create a generic staff handoff when a message asks for clinical advice."""
        if not is_clinical_question(message):
            return ScopeDecision(allowed=True)

        with self._sessions() as session, session.begin():
            handoff = Handoff(
                session_id=session_id,
                reason=HandoffReason.CLINICAL,
                summary_masked="Clinical question received; staff response requested.",
            )
            session.add(handoff)
            session.flush()
            return ScopeDecision(
                allowed=False,
                response=_clinical_response(language),
                handoff_id=handoff.id,
            )

    def guard_output(
        self, text: str, session_id: UUID | None, language: str
    ) -> GuardedOutput:
        """Use deterministic rules then an injected classifier before returning text."""
        reason = _find_output_violation(text)
        if reason is None:
            verdict = self._classifier.classify_output(mask_pii(text))
            if not 0.0 <= verdict.confidence <= 1.0:
                raise ValueError("Output classifier confidence must be between 0 and 1")
            if (
                verdict.is_violation
                or verdict.confidence < MIN_OUTPUT_CLASSIFIER_CONFIDENCE
            ):
                reason = "classifier_violation"

        if reason is None:
            return GuardedOutput(text=text, replaced=False)

        with self._sessions() as session, session.begin():
            session.add(
                AuditLog(
                    session_id=session_id,
                    actor="system",
                    action="scope_violation",
                    entity="message",
                    metadata_json_masked={"source": "scope_guard", "rule": reason},
                )
            )
        return GuardedOutput(
            text=_safe_fallback(language),
            replaced=True,
            reason=reason,
        )
