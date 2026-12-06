"""Application configuration tests."""

import pytest
from app.config import Settings


def test_settings_read_values_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENV", "test")
    monkeypatch.setenv("SMTP_PORT", "2525")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    settings = Settings.from_environment()

    assert settings.environment == "test"
    assert settings.smtp_port == 2525
    assert settings.database_url.endswith("@localhost:5433/autoclinic")


def test_settings_uses_configured_postgres_host_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_PORT", "55432")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    settings = Settings.from_environment()

    assert settings.database_url.endswith("@localhost:55432/autoclinic")


def test_settings_reject_non_integer_smtp_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SMTP_PORT", "not-a-port")

    with pytest.raises(ValueError, match="SMTP_PORT must be an integer"):
        Settings.from_environment()
