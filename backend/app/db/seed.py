"""Idempotently seed synthetic development data."""

import hashlib
import hmac
from datetime import date, datetime, time, timedelta
from typing import Any
from uuid import UUID, uuid5
from zoneinfo import ZoneInfo

from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import (
    Base,
    Clinic,
    Doctor,
    Patient,
    Slot,
    SlotStatus,
    Specialty,
)

SEED_NAMESPACE = UUID("6d2927a4-e3e8-4a46-90a0-2431710892b3")
SLOT_HOURS = (9, 10, 14, 15)

CLINICS: tuple[dict[str, Any], ...] = (
    {
        "key": "north",
        "name": "Synthetic North Clinic",
        "address": "1 Example Street",
        "city": "Example North",
        "phone": "+1-555-0100",
        "timezone": "Asia/Karachi",
    },
    {
        "key": "central",
        "name": "Synthetic Central Clinic",
        "address": "2 Example Street",
        "city": "Example Central",
        "phone": "+1-555-0101",
        "timezone": "America/Chicago",
    },
    {
        "key": "south",
        "name": "Synthetic South Clinic",
        "address": "3 Example Street",
        "city": "Example South",
        "phone": "+1-555-0102",
        "timezone": "Europe/London",
    },
)
SPECIALTIES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("general", "General Practice", "Aam tibbi mashwara", ("general", "aam doctor")),
    ("cardiology", "Cardiology", "Dil ka mahir", ("heart", "dil ka doctor")),
    ("dermatology", "Dermatology", "Jild ka mahir", ("skin", "jild ka doctor")),
    ("pediatrics", "Pediatrics", "Bachon ka doctor", ("children", "bachon ka doctor")),
    ("orthopedics", "Orthopedics", "Haddiyon ka mahir", ("bones", "haddiyan")),
    ("ent", "ENT", "Kan naak galay ka doctor", ("ear nose throat", "kan naak gala")),
    ("gynecology", "Gynecology", "Khawateen ka doctor", ("women", "khawateen")),
    ("dentistry", "Dentistry", "Danton ka doctor", ("teeth", "dant")),
)


def _seed_uuid(key: str) -> UUID:
    return uuid5(SEED_NAMESPACE, key)


def _insert_do_nothing(
    session: Session, model: type[Base], records: list[dict[str, Any]]
) -> None:
    if records:
        statement = insert(model).values(records)
        session.execute(statement.on_conflict_do_nothing(index_elements=["id"]))


def _phone_hash(phone: str, key: str) -> str:
    return hmac.new(key.encode(), phone.encode(), hashlib.sha256).hexdigest()


def _clinic_records() -> list[dict[str, Any]]:
    return [
        {
            "id": _seed_uuid(f"clinic:{clinic['key']}"),
            "name": clinic["name"],
            "address": clinic["address"],
            "city": clinic["city"],
            "phone": clinic["phone"],
            "hours_json": {"weekdays": "09:00-17:00"},
            "timezone": clinic["timezone"],
        }
        for clinic in CLINICS
    ]


def _specialty_records() -> list[dict[str, Any]]:
    return [
        {
            "id": _seed_uuid(f"specialty:{key}"),
            "name": name,
            "name_ur_roman": name_ur_roman,
            "keywords": list(keywords),
        }
        for key, name, name_ur_roman, keywords in SPECIALTIES
    ]


def _doctor_records() -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    records: list[dict[str, Any]] = []
    doctors: list[tuple[int, str]] = []
    for index in range(15):
        clinic = CLINICS[index % len(CLINICS)]
        specialty = SPECIALTIES[index % len(SPECIALTIES)]
        doctor_key = f"doctor:{index + 1:02d}"
        doctors.append((index, clinic["timezone"]))
        records.append(
            {
                "id": _seed_uuid(doctor_key),
                "name": f"Example Doctor {index + 1:02d}",
                "specialty_id": _seed_uuid(f"specialty:{specialty[0]}"),
                "clinic_id": _seed_uuid(f"clinic:{clinic['key']}"),
                "fee_pkr": 2500 + index * 250,
                "languages": ["en", "ur"]
                if index % 2 == 0
                else ["en", "ur", "roman_ur"],
                "active": True,
            }
        )
    return records, doctors


def _slot_records(
    doctors: list[tuple[int, str]], today: date | None
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for doctor_index, timezone_name in doctors:
        zone = ZoneInfo(timezone_name)
        first_day = today or datetime.now(zone).date()
        doctor_key = f"doctor:{doctor_index + 1:02d}"
        for day_index in range(14):
            slot_day = first_day + timedelta(days=day_index)
            if slot_day.weekday() >= 5:
                continue
            for slot_index, hour in enumerate(SLOT_HOURS):
                start_at = datetime.combine(slot_day, time(hour), tzinfo=zone)
                status = (
                    SlotStatus.BLOCKED.value
                    if (doctor_index + day_index + slot_index) % 11 == 0
                    else SlotStatus.OPEN.value
                )
                records.append(
                    {
                        "id": _seed_uuid(f"slot:{doctor_key}:{start_at.isoformat()}"),
                        "doctor_id": _seed_uuid(doctor_key),
                        "start_at": start_at,
                        "end_at": start_at + timedelta(minutes=30),
                        "status": status,
                    }
                )
    return records


def _patient_records(phone_hash_key: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index in range(1, 11):
        phone = f"+1-555-{100 + index:04d}"
        records.append(
            {
                "id": _seed_uuid(f"patient:{index:02d}"),
                "full_name": f"Synthetic Patient {index:02d}",
                "phone_hash": _phone_hash(phone, phone_hash_key),
                "phone_last4": phone[-4:],
                "dob": date(1980, 1, 1) + timedelta(days=index * 500),
            }
        )
    return records


def seed_database(
    database_url: str,
    environment: str,
    phone_hash_key: str,
    *,
    today: date | None = None,
) -> None:
    """Insert deterministic synthetic development rows; never create appointments."""
    if environment != "dev":
        raise RuntimeError("Refusing to seed unless ENV=dev")
    if not phone_hash_key:
        raise ValueError("PHONE_HASH_KEY must not be empty")

    clinics = _clinic_records()
    specialties = _specialty_records()
    doctors, doctor_timezones = _doctor_records()
    patients = _patient_records(phone_hash_key)
    slots = _slot_records(doctor_timezones, today)

    engine = create_engine(database_url)
    try:
        with Session(engine) as session, session.begin():
            _insert_do_nothing(session, Clinic, clinics)
            _insert_do_nothing(session, Specialty, specialties)
            _insert_do_nothing(session, Doctor, doctors)
            _insert_do_nothing(session, Patient, patients)
            _insert_do_nothing(session, Slot, slots)
    finally:
        engine.dispose()


def main() -> None:
    """Run the seed command using application settings."""
    seed_database(
        settings.database_url,
        settings.environment,
        settings.phone_hash_key,
    )
    print(
        "Synthetic development clinics, specialties, doctors, slots, "
        "and patients ensured."
    )


if __name__ == "__main__":
    main()
