"""Add core database integrity constraints.

Revision ID: 0002_integrity_constraints
Revises: 0001_core_database
Create Date: 2026-12-06
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002_integrity_constraints"
down_revision: str | None = "0001_core_database"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_check_constraint(
        "ck_doctors_fee_pkr_nonnegative", "doctors", "fee_pkr >= 0"
    )
    op.drop_index("ix_slots_doctor_id_start_at", table_name="slots")
    op.create_unique_constraint(
        "uq_slots_doctor_start_at", "slots", ["doctor_id", "start_at"]
    )
    op.create_check_constraint("ck_slots_end_after_start", "slots", "end_at > start_at")
    op.create_unique_constraint("uq_patients_phone_hash", "patients", ["phone_hash"])


def downgrade() -> None:
    op.drop_constraint("uq_patients_phone_hash", "patients", type_="unique")
    op.drop_constraint("ck_slots_end_after_start", "slots", type_="check")
    op.drop_constraint("uq_slots_doctor_start_at", "slots", type_="unique")
    op.create_index("ix_slots_doctor_id_start_at", "slots", ["doctor_id", "start_at"])
    op.drop_constraint("ck_doctors_fee_pkr_nonnegative", "doctors", type_="check")
