"""Environment-backed settings for the application."""

import json
import os
from dataclasses import dataclass, field

DEV_PHONE_HASH_KEY = "autoclinic-dev-only-phone-hash-key"
DEV_MOCK_OTP = "123456"
DEFAULT_EMERGENCY_NUMBERS = {
    "pk": "1122",
    "default": "your local emergency number",
}


@dataclass(frozen=True)
class Settings:
    """Local service configuration loaded from environment variables."""

    environment: str = "dev"
    log_level: str = "INFO"
    database_url: str = (
        "postgresql+psycopg://autoclinic:autoclinic_local_only"
        "@127.0.0.1:5433/autoclinic"
    )
    redis_url: str = "redis://localhost:6379/0"
    smtp_host: str = "localhost"
    smtp_port: int = 1025
    phone_hash_key: str = field(default=DEV_PHONE_HASH_KEY, repr=False)
    mock_otp: str | None = field(default=DEV_MOCK_OTP, repr=False)
    emergency_numbers: dict[str, str] = field(
        default_factory=lambda: DEFAULT_EMERGENCY_NUMBERS.copy()
    )

    @classmethod
    def from_environment(cls) -> "Settings":
        """Read supported settings from environment variables."""
        environment = os.getenv("ENV", "dev")
        phone_hash_key = os.getenv("PHONE_HASH_KEY")
        if not phone_hash_key:
            if environment != "dev":
                raise ValueError("PHONE_HASH_KEY is required when ENV is not dev")
            phone_hash_key = DEV_PHONE_HASH_KEY

        configured_mock_otp = os.getenv("MOCK_OTP")
        if environment == "dev":
            mock_otp = configured_mock_otp or DEV_MOCK_OTP
        else:
            if configured_mock_otp:
                raise ValueError("MOCK_OTP is only allowed when ENV=dev")
            mock_otp = None

        raw_emergency_numbers = os.getenv("EMERGENCY_NUMBERS_JSON")
        if raw_emergency_numbers:
            try:
                parsed_emergency_numbers = json.loads(raw_emergency_numbers)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "EMERGENCY_NUMBERS_JSON must contain a JSON object"
                ) from exc
            if (
                not isinstance(parsed_emergency_numbers, dict)
                or not parsed_emergency_numbers
                or any(
                    not isinstance(locale, str)
                    or not locale.strip()
                    or not isinstance(number, str)
                    or not number.strip()
                    for locale, number in parsed_emergency_numbers.items()
                )
            ):
                raise ValueError(
                    "EMERGENCY_NUMBERS_JSON must map locales to non-empty strings"
                )
            emergency_numbers = {
                locale.casefold(): number.strip()
                for locale, number in parsed_emergency_numbers.items()
            }
        else:
            emergency_numbers = DEFAULT_EMERGENCY_NUMBERS.copy()

        smtp_port = os.getenv("SMTP_PORT", "1025")
        try:
            parsed_smtp_port = int(smtp_port)
        except ValueError as exc:
            raise ValueError("SMTP_PORT must be an integer") from exc

        postgres_port = os.getenv("POSTGRES_PORT", "5433")
        try:
            parsed_postgres_port = int(postgres_port)
        except ValueError as exc:
            raise ValueError("POSTGRES_PORT must be an integer") from exc

        return cls(
            environment=environment,
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            database_url=os.getenv("DATABASE_URL")
            or (
                "postgresql+psycopg://autoclinic:autoclinic_local_only"
                f"@localhost:{parsed_postgres_port}/autoclinic"
            ),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            smtp_host=os.getenv("SMTP_HOST", "localhost"),
            smtp_port=parsed_smtp_port,
            phone_hash_key=phone_hash_key,
            mock_otp=mock_otp,
            emergency_numbers=emergency_numbers,
        )


settings = Settings.from_environment()
