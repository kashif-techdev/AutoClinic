"""Tests for the core Alembic migration."""

from io import StringIO
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

ROOT = Path(__file__).resolve().parents[2]


def migration_config(output: StringIO) -> Config:
    config = Config(str(ROOT / "alembic.ini"), output_buffer=output)
    config.stdout = output
    return config


def test_core_migration_remains_the_initial_revision() -> None:
    scripts = ScriptDirectory.from_config(migration_config(StringIO()))
    revision = scripts.get_revision("0001_core_database")

    assert revision is not None
    assert revision.revision == "0001_core_database"
    assert revision.down_revision is None


def test_core_migration_upgrade_and_downgrade_generate_sql() -> None:
    upgrade_sql = StringIO()
    command.upgrade(migration_config(upgrade_sql), "head", sql=True)

    downgrade_sql = StringIO()
    command.downgrade(migration_config(downgrade_sql), "head:base", sql=True)

    for table in (
        "clinics",
        "specialties",
        "doctors",
        "slots",
        "patients",
        "appointments",
    ):
        assert f"CREATE TABLE {table}" in upgrade_sql.getvalue()
    assert (
        "CREATE UNIQUE INDEX uq_appointments_confirmed_slot ON appointments (slot_id)"
        in upgrade_sql.getvalue()
    )
    assert "WHERE status = 'confirmed'" in upgrade_sql.getvalue()
    assert "DROP TABLE appointments" in downgrade_sql.getvalue()
    assert "DROP TYPE appointment_status" in downgrade_sql.getvalue()
    assert "DROP TYPE slot_status" in downgrade_sql.getvalue()
