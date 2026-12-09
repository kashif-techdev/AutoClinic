"""Prevent duplicate reminder schedules for one appointment time."""

from collections.abc import Sequence

from alembic import op

revision: str = "0006_reminder_idempotency"
down_revision: str | None = "0005_safety_identity_state"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_unique_constraint(
        "uq_reminders_appointment_send_at",
        "reminders",
        ["appointment_id", "send_at"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "uq_reminders_appointment_send_at", "reminders", type_="unique"
    )
