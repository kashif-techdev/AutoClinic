"""Environment-backed settings for the application."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Local service configuration loaded from environment variables."""

    environment: str = "dev"
    log_level: str = "INFO"
    database_url: str = (
        "postgresql+psycopg://autoclinic:autoclinic_local_only@localhost:5432/"
        "autoclinic"
    )
    redis_url: str = "redis://localhost:6379/0"
    smtp_host: str = "localhost"
    smtp_port: int = 1025

    @classmethod
    def from_environment(cls) -> "Settings":
        """Read supported settings from environment variables."""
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
            environment=os.getenv("ENV", "dev"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            database_url=os.getenv("DATABASE_URL")
            or (
                "postgresql+psycopg://autoclinic:autoclinic_local_only"
                f"@localhost:{parsed_postgres_port}/autoclinic"
            ),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            smtp_host=os.getenv("SMTP_HOST", "localhost"),
            smtp_port=parsed_smtp_port,
        )


settings = Settings.from_environment()
