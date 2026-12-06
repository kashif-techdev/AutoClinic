"""Persist slot hold ownership and expiry."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004_slot_holds"
down_revision: str | None = "0003_supporting_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "slots",
        sa.Column("held_by_session_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.add_column(
        "slots",
        sa.Column("held_until", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_slots_held_by_session_id_sessions",
        "slots",
        "sessions",
        ["held_by_session_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index("ix_slots_held_by_session_id", "slots", ["held_by_session_id"])


def downgrade() -> None:
    op.drop_index("ix_slots_held_by_session_id", table_name="slots")
    op.drop_constraint(
        "fk_slots_held_by_session_id_sessions", "slots", type_="foreignkey"
    )
    op.drop_column("slots", "held_until")
    op.drop_column("slots", "held_by_session_id")
