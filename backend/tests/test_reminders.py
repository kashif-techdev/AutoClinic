"""Unit tests for reminder transports and beat scheduling."""

from email.message import EmailMessage

from app.reminders.celery_app import celery_app
from app.reminders.channels import ConsoleChannel, EmailChannel, Notification
from app.reminders.tasks import dispatch_due_reminders


def test_console_channel_does_not_log_notification_contents(monkeypatch) -> None:
    records: list[tuple[object, ...]] = []

    def record(*args: object) -> None:
        records.append(args)

    monkeypatch.setattr("app.reminders.channels.logger.info", record)
    channel = ConsoleChannel()
    notification = Notification(
        "Private appointment subject",
        "Private patient and clinic logistics",
    )

    channel.send(notification, idempotency_key="reminder:private-id")

    assert records == [("Console notification delivered",)]
    assert notification.subject not in repr(records)
    assert notification.body not in repr(records)
    assert "reminder:private-id" not in repr(records)


def test_email_channel_sends_to_configured_sink_with_stable_message_id(
    monkeypatch,
) -> None:
    sent: list[EmailMessage] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, *, timeout: float) -> None:
            assert (host, port, timeout) == ("mailhog", 1025, 10.0)

        def __enter__(self) -> "FakeSMTP":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def send_message(self, message: EmailMessage) -> None:
            sent.append(message)

    monkeypatch.setattr("app.reminders.channels.smtplib.SMTP", FakeSMTP)
    channel = EmailChannel(
        host="mailhog",
        port=1025,
        recipient="demo@autoclinic.local",
        sender="noreply@autoclinic.local",
    )
    notification = Notification("Appointment reminder", "Synthetic logistics only.")

    channel.send(notification, idempotency_key="reminder:test-id")
    channel.send(notification, idempotency_key="reminder:test-id")

    assert len(sent) == 2
    assert sent[0]["To"] == "demo@autoclinic.local"
    assert sent[0]["Message-ID"] == sent[1]["Message-ID"]
    assert sent[0].get_content().strip() == notification.body


def test_celery_beat_schedules_due_reminder_dispatch_every_minute() -> None:
    schedule = celery_app.conf.beat_schedule[
        "dispatch-due-reminders-every-minute"
    ]

    assert schedule["task"] == "app.reminders.tasks.dispatch_due_reminders"
    assert schedule["schedule"] == 60.0
    assert dispatch_due_reminders.name == schedule["task"]
