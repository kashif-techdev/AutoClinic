"""PII masking and canonical phone hashing helpers."""

import hashlib
import hmac
import re

_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_ISO_DATE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")
_NUMERIC_DATE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_TEXT_DATE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b",
    re.IGNORECASE,
)
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{5,}\d(?!\w)")


def normalize_phone(phone: str) -> str:
    """Return digits-only phone form or reject values outside E.164 length bounds."""
    digits = re.sub(r"\D", "", phone)
    if not 7 <= len(digits) <= 15:
        raise ValueError("Phone number must contain between 7 and 15 digits")
    return digits


def hash_phone(phone: str, key: str) -> str:
    """Return an HMAC-SHA256 digest of a canonicalized phone number."""
    if not key:
        raise ValueError("Phone hash key must not be empty")
    canonical_phone = normalize_phone(phone)
    return hmac.new(
        key.encode("utf-8"), canonical_phone.encode("ascii"), hashlib.sha256
    ).hexdigest()


def mask_email(text: str) -> str:
    """Replace email addresses with a fixed marker."""
    return _EMAIL.sub("<EMAIL>", text)


def mask_dob(text: str) -> str:
    """Replace common numeric and month-name date formats with a fixed marker."""
    masked = _ISO_DATE.sub("<DOB>", text)
    masked = _NUMERIC_DATE.sub("<DOB>", masked)
    return _TEXT_DATE.sub("<DOB>", masked)


def mask_phone(text: str) -> str:
    """Replace phone-like digit sequences with a fixed marker."""
    return _PHONE.sub("<PHONE>", text)


def mask_pii(text: str) -> str:
    """Mask emails, dates, and phone numbers in a text value."""
    return mask_phone(mask_dob(mask_email(text)))
