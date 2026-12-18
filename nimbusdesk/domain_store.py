import json
import os
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

fixture_path = Path("/data/service_state.json")
schema_path = Path(__file__).with_name("domain_schema.sql")


def connect():
    timeout = int(os.environ.get("DB_STATEMENT_TIMEOUT_MS", "5000"))
    return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3,
                           options=f"-c statement_timeout={timeout}", row_factory=dict_row)


def load_fixture() -> dict:
    return json.loads(fixture_path.read_text(encoding="utf-8"))


def seed(fixture: dict) -> None:
    with connect() as db, db.cursor() as cursor:
        # Serialize schema bootstrap and seed across service starts and make seed.
        cursor.execute("SELECT pg_advisory_xact_lock(307897142)")
        cursor.execute(schema_path.read_text(encoding="utf-8"))
        cursor.executemany(
            """INSERT INTO domain.accounts VALUES
               (%(tenant_id)s, %(name)s, %(plan)s, %(region)s, %(storage_used_gib)s, %(storage_limit_gib)s)
               ON CONFLICT (tenant_id) DO NOTHING""",
            fixture["accounts"],
        )
        cursor.executemany(
            """INSERT INTO domain.service_statuses VALUES
               (%(service_id)s, %(region)s, %(status)s, %(incident_id)s, %(description)s)
               ON CONFLICT (service_id, region) DO NOTHING""",
            fixture["service_statuses"],
        )
        cursor.executemany(
            """INSERT INTO domain.tickets
               (ticket_id, tenant_id, user_id, service_id, subject, description, priority, status)
               VALUES (%(ticket_id)s, %(tenant_id)s, %(user_id)s, %(service_id)s,
                       %(subject)s, %(description)s, %(priority)s, %(status)s)
               ON CONFLICT (ticket_id) DO NOTHING""",
            fixture["tickets"],
        )


if __name__ == "__main__":
    seed(load_fixture())
    print("NimbusDesk state seeded")
