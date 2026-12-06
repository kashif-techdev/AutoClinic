"""Persist emergency and identity-verification session state."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_safety_identity_state"
down_revision: str | None = "0004_slot_holds"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "sessions",
        sa.Column(
            "emergency_active",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "sessions",
        sa.Column(
            "verification_attempts",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
    )
    op.add_column(
        "sessions",
        sa.Column("verification_locked_until", sa.DateTime(timezone=True)),
    )
    op.create_check_constraint(
        "ck_sessions_verification_attempts_nonnegative",
        "sessions",
        "verification_attempts >= 0",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_sessions_verification_attempts_nonnegative", "sessions", type_="check"
    )
    op.drop_column("sessions", "verification_locked_until")
    op.drop_column("sessions", "verification_attempts")
    op.drop_column("sessions", "emergency_active")
