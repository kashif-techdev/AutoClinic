"""Environment-backed settings for the application."""

import os
from dataclasses import dataclass, field

DEV_PHONE_HASH_KEY = "autoclinic-dev-only-phone-hash-key"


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

    @classmethod
    def from_environment(cls) -> "Settings":
        """Read supported settings from environment variables."""
        environment = os.getenv("ENV", "dev")
        phone_hash_key = os.getenv("PHONE_HASH_KEY")
        if not phone_hash_key:
            if environment != "dev":
                raise ValueError("PHONE_HASH_KEY is required when ENV is not dev")
            phone_hash_key = DEV_PHONE_HASH_KEY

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
        )


settings = Settings.from_environment()
