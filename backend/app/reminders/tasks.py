"""Retry-safe Celery entry points for appointment reminders."""

import smtplib

from sqlalchemy.exc import SQLAlchemyError

from app.db.session import SessionFactory
from app.reminders.celery_app import celery_app
from app.reminders.channels import configured_channel
from app.reminders.service import ReminderService


# Celery has no bundled type stubs; the task function itself remains fully typed.
@celery_app.task(  # type: ignore[misc]
    name="app.reminders.tasks.dispatch_due_reminders",
    autoretry_for=(OSError, SQLAlchemyError, smtplib.SMTPException),
    retry_backoff=True,
    retry_kwargs={"max_retries": 5},
)
def dispatch_due_reminders() -> int:
    """Dispatch due reminder rows, retrying transient database/SMTP failures."""
    return ReminderService(SessionFactory, configured_channel()).dispatch_due()
