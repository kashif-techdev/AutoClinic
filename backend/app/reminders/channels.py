"""Notification transports for synthetic appointment logistics."""

import logging
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from hashlib import sha256
from typing import Protocol

from app.config import Settings, settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Notification:
    """A patient-independent notification subject and body."""

    subject: str
    body: str


class NotificationChannel(Protocol):
    """Transport interface shared by console and SMTP notifications."""

    name: str

    def send(self, notification: Notification, *, idempotency_key: str) -> None:
        """Deliver a notification using its stable idempotency key."""


class ConsoleChannel:
    """Write synthetic, patient-independent notifications to the application log."""

    name = "console"

    def send(self, notification: Notification, *, idempotency_key: str) -> None:
        """Log an appointment notification without patient contact data."""
        logger.info(
            "Notification %s: %s\n%s",
            idempotency_key,
            notification.subject,
            notification.body,
        )


class EmailChannel:
    """Send notifications to a configured local/demo sink through SMTP."""

    name = "email"

    def __init__(
        self,
        *,
        host: str,
        port: int,
        recipient: str,
        sender: str,
        timeout: float = 10.0,
    ) -> None:
        self._host = host
        self._port = port
        self._recipient = recipient
        self._sender = sender
        self._timeout = timeout

    def send(self, notification: Notification, *, idempotency_key: str) -> None:
        """Send to the configured demo inbox with a stable Message-ID."""
        message = EmailMessage()
        message["From"] = self._sender
        message["To"] = self._recipient
        message["Subject"] = notification.subject
        message["Message-ID"] = (
            f"<{sha256(idempotency_key.encode()).hexdigest()}@autoclinic.local>"
        )
        message.set_content(notification.body)
        with smtplib.SMTP(self._host, self._port, timeout=self._timeout) as smtp:
            smtp.send_message(message)


def configured_channel(
    app_settings: Settings = settings,
) -> NotificationChannel:
    """Construct the notification transport selected by application settings."""
    if app_settings.reminder_channel == "email":
        return EmailChannel(
            host=app_settings.smtp_host,
            port=app_settings.smtp_port,
            recipient=app_settings.reminder_email_to,
            sender=app_settings.reminder_from_email,
        )
    return ConsoleChannel()
