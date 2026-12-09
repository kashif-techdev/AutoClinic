"""Unit tests for local safety rules and PII utilities."""

import pytest
from app.safety.emergency import (
    ClassifierVerdict,
    EmergencyDetector,
    acknowledges_safety,
    emergency_response,
)
from app.safety.identity import IdentityVerificationService
from app.safety.pii import hash_phone, mask_pii, normalize_phone
from app.safety.scope_guard import conversation_disclaimer, is_clinical_question
from sqlalchemy.orm import sessionmaker


class FakeLLM:
    """Deterministic classifier double; never calls an external provider."""

    def __init__(self, verdict: ClassifierVerdict) -> None:
        self.verdict = verdict
        self.inputs: list[str] = []

    def classify(self, message: str) -> ClassifierVerdict:
        self.inputs.append(message)
        return self.verdict


def test_emergency_rules_cover_english_and_roman_urdu_before_classifier() -> None:
    fake = FakeLLM(ClassifierVerdict(False, 0.99, "not urgent"))
    detector = EmergencyDetector(fake)

    english = detector.detect("The person has severe chest pain.")
    roman_urdu = detector.detect("Mujhe saans nahi aa rahi.")
    allergy = detector.detect("The person's throat is swelling from an allergy.")

    assert english.is_emergency and english.source == "rules"
    assert roman_urdu.is_emergency and roman_urdu.source == "rules"
    assert allergy.is_emergency and allergy.source == "rules"
    assert fake.inputs == []


def test_classifier_is_called_for_ambiguous_masked_text_and_uncertainty_is_urgent() -> (
    None
):
    fake = FakeLLM(ClassifierVerdict(False, 0.4, "uncertain"))
    detector = EmergencyDetector(fake)

    result = detector.detect("I feel dizzy; call +1 (555) 010-1234.")

    assert result.is_emergency
    assert result.source == "classifier"
    assert len(fake.inputs) == 1
    assert "+1 (555) 010-1234" not in fake.inputs[0]
    assert "<PHONE>" in fake.inputs[0]


def test_confident_negative_classifier_result_is_not_an_emergency() -> None:
    fake = FakeLLM(ClassifierVerdict(False, 0.95, "not urgent"))

    result = EmergencyDetector(fake).detect("I feel dizzy.")

    assert not result.is_emergency
    assert result.source == "classifier"


def test_emergency_detection_skips_classifier_for_nonurgent_text() -> None:
    fake = FakeLLM(ClassifierVerdict(True, 0.2, "unused"))

    result = EmergencyDetector(fake).detect("I need to find a dermatologist.")

    assert not result.is_emergency
    assert result.source == "none"
    assert fake.inputs == []


def test_safety_acknowledgement_is_explicit_and_bilingual() -> None:
    assert acknowledges_safety("I am safe now.")
    assert acknowledges_safety("Main abhi mehfooz hoon.")
    assert not acknowledges_safety("I am not safe.")
    assert not acknowledges_safety("I am not safe now.")
    assert not acknowledges_safety("Main mehfooz nahi hoon.")
    assert not acknowledges_safety("Please book me an appointment.")


def test_emergency_guidance_uses_configured_locale_number() -> None:
    response = emergency_response("roman_ur", "ur-PK", {"pk": "1122"})

    assert "1122" in response
    assert "Appointment ka intezar na karein" in response


def test_clinical_input_detection_does_not_block_specialty_search() -> None:
    assert is_clinical_question("I have a fever and need advice.")
    assert is_clinical_question("Mujhe bukhar aur dard hai.")
    assert is_clinical_question("Meri bimari ki tashkhees karein.")
    assert not is_clinical_question("I need a skin doctor.")
    assert not is_clinical_question("Can you find a pediatrician?")


def test_conversation_disclaimer_is_localized() -> None:
    assert "not a doctor" in conversation_disclaimer("en")
    assert "doctor nahi" in conversation_disclaimer("roman_ur")


def test_pii_masking_and_phone_hashing_use_canonical_phone() -> None:
    message = "Call +1 (555) 010-1234; DOB 02/03/1990; email patient@example.test."

    masked = mask_pii(message)

    assert "<PHONE>" in masked
    assert "<DOB>" in masked
    assert "<EMAIL>" in masked
    assert "+1 (555) 010-1234" not in masked
    assert hash_phone("+1 (555) 010-1234", "test-key") == hash_phone(
        "15550101234", "test-key"
    )
    assert normalize_phone("+1 (555) 010-1234") == "15550101234"


def test_phone_hash_rejects_empty_key_and_invalid_number() -> None:
    with pytest.raises(ValueError, match="key must not be empty"):
        hash_phone("15550101234", "")
    with pytest.raises(ValueError, match="between 7 and 15 digits"):
        normalize_phone("1234")


def test_identity_verification_cannot_start_outside_dev() -> None:
    with pytest.raises(RuntimeError, match="only available in dev"):
        IdentityVerificationService(
            sessionmaker(),
            environment="prod",
            phone_hash_key="test-key",
            mock_otp="123456",
        )
