"""Celery worker and beat configuration for reminder dispatch."""

from celery import Celery

from app.config import settings

celery_app = Celery(
    "autoclinic",
    broker=settings.redis_url,
    include=["app.reminders.tasks"],
)
celery_app.conf.update(
    enable_utc=True,
    timezone="UTC",
    beat_schedule={
        "dispatch-due-reminders-every-minute": {
            "task": "app.reminders.tasks.dispatch_due_reminders",
            "schedule": 60.0,
        }
    },
)
