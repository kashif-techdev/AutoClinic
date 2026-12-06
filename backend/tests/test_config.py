"""Application configuration tests."""

import pytest
from app.config import Settings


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
