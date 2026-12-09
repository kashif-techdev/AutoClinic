"""Environment-backed settings for the application."""

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

DEV_PHONE_HASH_KEY = "autoclinic-dev-only-phone-hash-key"
DEV_MOCK_OTP = "123456"
DEFAULT_EMERGENCY_NUMBERS = {
    "pk": "1122",
    "default": "your local emergency number",
}
_SUPPORTED_LLM_PROVIDERS = {"gemini", "xai", "fake"}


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
    reminder_channel: str = "console"
    reminder_email_to: str = "demo@autoclinic.local"
    reminder_from_email: str = "noreply@autoclinic.local"
    admin_token: str | None = field(default=None, repr=False)
    cors_origins: tuple[str, ...] = ("http://localhost:5173",)
    phone_hash_key: str = field(default=DEV_PHONE_HASH_KEY, repr=False)
    mock_otp: str | None = field(default=DEV_MOCK_OTP, repr=False)
    emergency_numbers: dict[str, str] = field(
        default_factory=lambda: DEFAULT_EMERGENCY_NUMBERS.copy()
    )
    llm_provider_fast: str = "fake"
    llm_model_fast: str = "fake-scripted"
    llm_provider_main: str = "fake"
    llm_model_main: str = "fake-scripted"
    llm_fallback_provider: str | None = None
    llm_fallback_model: str | None = None
    gemini_api_key: str | None = field(default=None, repr=False)
    xai_api_key: str | None = field(default=None, repr=False)
    llm_cache_enabled: bool = False
    llm_cache_dir: Path = Path(".cache/llm")
    llm_rate_limit_rpm: int = 15
    llm_max_attempts: int = 3
    llm_free_tier_provider: bool = False
    rag_persist_dir: Path = Path(".cache/chroma")
    rag_similarity_threshold: float = 0.35
    rag_top_k: int = 3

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
        reminder_channel = os.getenv("REMINDER_CHANNEL", "console").casefold()
        if reminder_channel not in {"console", "email"}:
            raise ValueError("REMINDER_CHANNEL must be console or email")
        cors_origins = tuple(
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS", "http://localhost:5173"
            ).split(",")
            if origin.strip()
        )
        if not cors_origins or "*" in cors_origins:
            raise ValueError("CORS_ORIGINS must contain explicit origins")

        postgres_port = os.getenv("POSTGRES_PORT", "5433")
        try:
            parsed_postgres_port = int(postgres_port)
        except ValueError as exc:
            raise ValueError("POSTGRES_PORT must be an integer") from exc

        llm_provider_fast = os.getenv("LLM_PROVIDER_FAST", "fake").casefold()
        llm_provider_main = os.getenv("LLM_PROVIDER_MAIN", "fake").casefold()
        llm_fallback_provider = (
            os.getenv("LLM_FALLBACK_PROVIDER", "").strip().casefold()
        )
        llm_fallback_model = os.getenv("LLM_FALLBACK_MODEL", "").strip()
        configured_providers = [llm_provider_fast, llm_provider_main]
        if llm_fallback_provider:
            configured_providers.append(llm_fallback_provider)
        for provider in configured_providers:
            if provider not in _SUPPORTED_LLM_PROVIDERS:
                raise ValueError(f"Unsupported LLM provider: {provider}")
        if bool(llm_fallback_provider) != bool(llm_fallback_model):
            raise ValueError(
                "LLM_FALLBACK_PROVIDER and LLM_FALLBACK_MODEL must be set together"
            )

        llm_rate_limit_rpm = _positive_int("LLM_RATE_LIMIT_RPM", "15")
        llm_max_attempts = _positive_int("LLM_MAX_ATTEMPTS", "3")
        llm_cache_enabled = _environment_bool("LLM_CACHE", "0")
        if llm_cache_enabled and environment not in {"dev", "eval"}:
            raise ValueError("LLM_CACHE=1 is only allowed when ENV is dev or eval")
        llm_free_tier_provider = _environment_bool("LLM_FREE_TIER_PROVIDER", "0")
        if llm_free_tier_provider and environment != "dev":
            logging.getLogger(__name__).warning(
                "A free-tier LLM provider is configured while ENV is not dev; "
                "verify provider data-use terms and quotas"
            )
        rag_similarity_threshold = _unit_interval(
            "RAG_SIMILARITY_THRESHOLD", "0.35"
        )
        rag_top_k = _positive_int("RAG_TOP_K", "3")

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
            reminder_channel=reminder_channel,
            reminder_email_to=_required_nonempty(
                "REMINDER_EMAIL_TO", "demo@autoclinic.local"
            ),
            reminder_from_email=_required_nonempty(
                "REMINDER_FROM_EMAIL", "noreply@autoclinic.local"
            ),
            admin_token=os.getenv("ADMIN_TOKEN") or None,
            cors_origins=cors_origins,
            phone_hash_key=phone_hash_key,
            mock_otp=mock_otp,
            emergency_numbers=emergency_numbers,
            llm_provider_fast=llm_provider_fast,
            llm_model_fast=_required_nonempty("LLM_MODEL_FAST", "fake-scripted"),
            llm_provider_main=llm_provider_main,
            llm_model_main=_required_nonempty("LLM_MODEL_MAIN", "fake-scripted"),
            llm_fallback_provider=llm_fallback_provider or None,
            llm_fallback_model=llm_fallback_model or None,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            xai_api_key=os.getenv("XAI_API_KEY") or None,
            llm_cache_enabled=llm_cache_enabled,
            llm_cache_dir=Path(os.getenv("LLM_CACHE_DIR", ".cache/llm")),
            llm_rate_limit_rpm=llm_rate_limit_rpm,
            llm_max_attempts=llm_max_attempts,
            llm_free_tier_provider=llm_free_tier_provider,
            rag_persist_dir=Path(
                os.getenv("RAG_PERSIST_DIR", ".cache/chroma")
            ),
            rag_similarity_threshold=rag_similarity_threshold,
            rag_top_k=rag_top_k,
        )


def _positive_int(name: str, default: str) -> int:
    value = os.getenv(name, default)
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1")
    return parsed


def _unit_interval(name: str, default: str) -> float:
    value = os.getenv(name, default)
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number between 0 and 1") from exc
    if not 0 <= parsed <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return parsed


def _environment_bool(name: str, default: str) -> bool:
    value = os.getenv(name, default).casefold()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


def _required_nonempty(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


settings = Settings.from_environment()
