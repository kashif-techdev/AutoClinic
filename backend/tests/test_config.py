"""Application configuration tests."""

import pytest
from app.config import Settings


@pytest.fixture(autouse=True)
def clear_llm_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LLM_PROVIDER_FAST",
        "LLM_MODEL_FAST",
        "LLM_PROVIDER_MAIN",
        "LLM_MODEL_MAIN",
        "LLM_FALLBACK_PROVIDER",
        "LLM_FALLBACK_MODEL",
        "GEMINI_API_KEY",
        "XAI_API_KEY",
        "LLM_CACHE",
        "LLM_CACHE_DIR",
        "LLM_RATE_LIMIT_RPM",
        "LLM_MAX_ATTEMPTS",
        "LLM_FREE_TIER_PROVIDER",
        "RAG_PERSIST_DIR",
        "RAG_SIMILARITY_THRESHOLD",
        "RAG_TOP_K",
        "REMINDER_CHANNEL",
        "REMINDER_EMAIL_TO",
        "REMINDER_FROM_EMAIL",
        "ADMIN_TOKEN",
        "CORS_ORIGINS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_settings_read_values_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENV", "test")
    monkeypatch.setenv("SMTP_PORT", "2525")
    monkeypatch.setenv("PHONE_HASH_KEY", "test-phone-hash-key")
    monkeypatch.delenv("MOCK_OTP", raising=False)
    monkeypatch.setenv("EMERGENCY_NUMBERS_JSON", '{"pk":"1122","us":"911"}')
    monkeypatch.delenv("DATABASE_URL", raising=False)

    settings = Settings.from_environment()

    assert settings.environment == "test"
    assert settings.smtp_port == 2525
    assert settings.database_url.endswith("@localhost:5433/autoclinic")
    assert settings.phone_hash_key == "test-phone-hash-key"
    assert settings.mock_otp is None
    assert settings.emergency_numbers == {"pk": "1122", "us": "911"}


def test_settings_uses_dev_only_phone_hash_key_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.delenv("PHONE_HASH_KEY", raising=False)
    monkeypatch.delenv("MOCK_OTP", raising=False)

    assert (
        Settings.from_environment().phone_hash_key
        == "autoclinic-dev-only-phone-hash-key"
    )
    assert Settings.from_environment().mock_otp == "123456"


def test_settings_reject_mock_otp_outside_dev(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("PHONE_HASH_KEY", "private-phone-hash-key")
    monkeypatch.setenv("MOCK_OTP", "123456")

    with pytest.raises(ValueError, match="MOCK_OTP is only allowed"):
        Settings.from_environment()


def test_settings_reject_invalid_emergency_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("EMERGENCY_NUMBERS_JSON", "not-json")

    with pytest.raises(ValueError, match="EMERGENCY_NUMBERS_JSON"):
        Settings.from_environment()


def test_settings_requires_phone_hash_key_outside_dev(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("PHONE_HASH_KEY", raising=False)
    monkeypatch.delenv("MOCK_OTP", raising=False)

    with pytest.raises(ValueError, match="PHONE_HASH_KEY is required"):
        Settings.from_environment()


def test_settings_uses_configured_postgres_host_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.delenv("PHONE_HASH_KEY", raising=False)
    monkeypatch.delenv("MOCK_OTP", raising=False)
    monkeypatch.setenv("POSTGRES_PORT", "55432")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    settings = Settings.from_environment()

    assert settings.database_url.endswith("@localhost:55432/autoclinic")


def test_settings_reject_non_integer_smtp_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.delenv("PHONE_HASH_KEY", raising=False)
    monkeypatch.delenv("MOCK_OTP", raising=False)
    monkeypatch.setenv("SMTP_PORT", "not-a-port")

    with pytest.raises(ValueError, match="SMTP_PORT must be an integer"):
        Settings.from_environment()


def test_settings_configure_llm_roles_cache_and_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("LLM_PROVIDER_FAST", "gemini")
    monkeypatch.setenv("LLM_MODEL_FAST", "test-fast-model")
    monkeypatch.setenv("LLM_PROVIDER_MAIN", "xai")
    monkeypatch.setenv("LLM_MODEL_MAIN", "test-main-model")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "test-fallback-model")
    monkeypatch.setenv("XAI_API_KEY", "local-test-key")
    monkeypatch.setenv("LLM_CACHE", "1")
    monkeypatch.setenv("LLM_CACHE_DIR", ".test-llm-cache")
    monkeypatch.setenv("LLM_RATE_LIMIT_RPM", "9")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("LLM_FREE_TIER_PROVIDER", "0")

    settings = Settings.from_environment()

    assert settings.llm_provider_fast == "gemini"
    assert settings.llm_model_fast == "test-fast-model"
    assert settings.llm_provider_main == "xai"
    assert settings.llm_model_main == "test-main-model"
    assert settings.llm_fallback_provider == "gemini"
    assert settings.llm_fallback_model == "test-fallback-model"
    assert settings.xai_api_key == "local-test-key"
    assert settings.llm_cache_enabled
    assert str(settings.llm_cache_dir) == ".test-llm-cache"
    assert settings.llm_rate_limit_rpm == 9
    assert settings.llm_max_attempts == 2


def test_settings_reject_llm_cache_outside_dev_and_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "test")
    monkeypatch.setenv("PHONE_HASH_KEY", "test-phone-hash-key")
    monkeypatch.delenv("MOCK_OTP", raising=False)
    monkeypatch.setenv("LLM_CACHE", "1")

    with pytest.raises(ValueError, match="only allowed when ENV is dev or eval"):
        Settings.from_environment()


def test_settings_reject_non_positive_llm_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("LLM_RATE_LIMIT_RPM", "0")

    with pytest.raises(ValueError, match="LLM_RATE_LIMIT_RPM must be at least 1"):
        Settings.from_environment()


def test_settings_reject_incomplete_llm_fallback_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "xai")
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)

    with pytest.raises(ValueError, match="must be set together"):
        Settings.from_environment()


def test_settings_configure_rag_storage_and_retrieval_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("RAG_PERSIST_DIR", ".test-rag")
    monkeypatch.setenv("RAG_SIMILARITY_THRESHOLD", "0.42")
    monkeypatch.setenv("RAG_TOP_K", "5")

    settings = Settings.from_environment()

    assert str(settings.rag_persist_dir) == ".test-rag"
    assert settings.rag_similarity_threshold == 0.42
    assert settings.rag_top_k == 5


def test_settings_reject_out_of_range_rag_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("RAG_SIMILARITY_THRESHOLD", "1.1")

    with pytest.raises(ValueError, match="RAG_SIMILARITY_THRESHOLD"):
        Settings.from_environment()


def test_settings_configure_reminder_delivery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("REMINDER_CHANNEL", "EMAIL")
    monkeypatch.setenv("REMINDER_EMAIL_TO", "synthetic@example.test")
    monkeypatch.setenv("REMINDER_FROM_EMAIL", "autoclinic@example.test")

    settings = Settings.from_environment()

    assert settings.reminder_channel == "email"
    assert settings.reminder_email_to == "synthetic@example.test"
    assert settings.reminder_from_email == "autoclinic@example.test"


def test_settings_reject_unknown_reminder_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("REMINDER_CHANNEL", "whatsapp")

    with pytest.raises(ValueError, match="REMINDER_CHANNEL must be console or email"):
        Settings.from_environment()


def test_settings_configure_admin_token_and_cors_origins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("ADMIN_TOKEN", "local-admin-token")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173,https://demo.test")

    settings = Settings.from_environment()

    assert settings.admin_token == "local-admin-token"
    assert settings.cors_origins == ("http://localhost:5173", "https://demo.test")


def test_settings_reject_wildcard_cors_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("CORS_ORIGINS", "*")

    with pytest.raises(ValueError, match="CORS_ORIGINS must contain explicit origins"):
        Settings.from_environment()
