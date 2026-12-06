"""Add supporting tables."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_supporting_tables"
down_revision: str | None = "0002_integrity_constraints"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

handoff_reason = postgresql.ENUM(
    "emergency",
    "clinical",
    "ambiguous",
    "user_request",
    "kb_miss",
    name="handoff_reason",
    create_type=False,
)
handoff_status = postgresql.ENUM(
    "open", "resolved", name="handoff_status", create_type=False
)
_timestamp = sa.DateTime(timezone=True)
_server_now = sa.text("now()")


def upgrade() -> None:
    op.execute(
        "CREATE TYPE handoff_reason AS ENUM "
        "('emergency', 'clinical', 'ambiguous', 'user_request', 'kb_miss')"
    )
    op.execute("CREATE TYPE handoff_status AS ENUM ('open', 'resolved')")

    op.create_table(
        "sessions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("patient_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column(
            "verified", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column("created_at", _timestamp, server_default=_server_now, nullable=False),
        sa.Column("expires_at", _timestamp, nullable=False),
        sa.ForeignKeyConstraint(["patient_id"], ["patients.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_sessions_patient_id_created_at",
        "sessions",
        ["patient_id", "created_at"],
    )
    op.create_index("ix_sessions_expires_at", "sessions", ["expires_at"])
    op.create_table(
        "messages",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("content_masked", sa.Text(), nullable=False),
        sa.Column("created_at", _timestamp, server_default=_server_now, nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_messages_session_id_created_at",
        "messages",
        ["session_id", "created_at"],
    )
    op.create_table(
        "handoffs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("reason", handoff_reason, nullable=False),
        sa.Column("summary_masked", sa.Text(), nullable=False),
        sa.Column(
            "status",
            handoff_status,
            server_default=sa.text("'open'"),
            nullable=False,
        ),
        sa.Column("created_at", _timestamp, server_default=_server_now, nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_handoffs_session_id_created_at",
        "handoffs",
        ["session_id", "created_at"],
    )
    op.create_index(
        "ix_handoffs_status_created_at", "handoffs", ["status", "created_at"]
    )
    op.create_table(
        "reminders",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("appointment_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("send_at", _timestamp, nullable=False),
        sa.Column("channel", sa.String(length=32), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["appointment_id"], ["appointments.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_reminders_appointment_id", "reminders", ["appointment_id"])
    op.create_index("ix_reminders_status_send_at", "reminders", ["status", "send_at"])
    op.create_table(
        "audit_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("actor", sa.String(length=64), nullable=False),
        sa.Column("action", sa.String(length=100), nullable=False),
        sa.Column("entity", sa.String(length=100), nullable=False),
        sa.Column("entity_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("metadata_json_masked", sa.JSON(), nullable=False),
        sa.Column("created_at", _timestamp, server_default=_server_now, nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_audit_logs_session_id_created_at",
        "audit_logs",
        ["session_id", "created_at"],
    )
    op.create_index("ix_audit_logs_created_at", "audit_logs", ["created_at"])
    op.create_table(
        "llm_calls",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column(
            "cached", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column("error_code", sa.String(length=100), nullable=True),
        sa.Column("est_cost_usd", sa.Numeric(precision=12, scale=8), nullable=True),
        sa.Column("created_at", _timestamp, server_default=_server_now, nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_llm_calls_session_id_created_at",
        "llm_calls",
        ["session_id", "created_at"],
    )
    op.create_index("ix_llm_calls_created_at", "llm_calls", ["created_at"])


def downgrade() -> None:
    op.drop_table("llm_calls")
    op.drop_table("audit_logs")
    op.drop_table("reminders")
    op.drop_table("handoffs")
    op.drop_table("messages")
    op.drop_table("sessions")
    op.execute("DROP TYPE handoff_status")
    op.execute("DROP TYPE handoff_reason")
