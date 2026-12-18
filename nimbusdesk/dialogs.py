import os
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb
from pydantic import BaseModel

from nimbusdesk.auth import Identity
from nimbusdesk.domain_store import connect


class DialogNotFound(RuntimeError):
    pass


class DialogBusy(RuntimeError):
    pass


class RequestKeyConflict(RuntimeError):
    pass


class Dialog(BaseModel):
    dialog_id: UUID
    created_at: datetime


class DialogRequest(BaseModel):
    request_id: UUID
    state: Literal["running", "completed", "limit", "error", "cancelled"]
    created_at: datetime
    finished_at: datetime | None
    agent_profile: str | None = None
    config_revision: str | None = None


class Message(BaseModel):
    request_id: UUID
    role: Literal["user", "assistant"]
    content: str


class DialogDetail(Dialog):
    messages: list[Message]
    requests: list[DialogRequest]


def initialize_state() -> None:
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(307897144)")
        db.execute(Path(__file__).with_name("dialog_schema.sql").read_text(encoding="utf-8"))
        db.execute(
            """WITH interrupted AS MATERIALIZED (
                   SELECT DISTINCT dialog_id FROM assistant.requests WHERE state = 'running'
               ), unlocked AS MATERIALIZED (
                   SELECT dialog_id FROM interrupted
                   WHERE pg_try_advisory_xact_lock(hashtextextended(dialog_id::text, 307897145))
               )
               UPDATE assistant.requests AS r SET state = 'error', finished_at = now()
               FROM unlocked WHERE r.dialog_id = unlocked.dialog_id AND r.state = 'running'"""
        )


def create_dialog(caller: Identity) -> Dialog:
    with connect() as db:
        return Dialog.model_validate(db.execute(
            "INSERT INTO assistant.dialogs (dialog_id, tenant_id, user_id) VALUES (%s, %s, %s) RETURNING *",
            (uuid4(), *caller.owner),
        ).fetchone())


def list_dialogs(caller: Identity) -> list[Dialog]:
    with connect() as db:
        rows = db.execute(
            """SELECT * FROM assistant.dialogs WHERE tenant_id = %s AND user_id = %s
               ORDER BY created_at DESC, dialog_id LIMIT 100""", caller.owner,
        ).fetchall()
    return [Dialog.model_validate(row) for row in rows]


def owned_dialog(db, caller: Identity, dialog_id: UUID) -> Dialog:
    row = db.execute(
        "SELECT * FROM assistant.dialogs WHERE dialog_id = %s AND tenant_id = %s AND user_id = %s",
        (dialog_id, *caller.owner),
    ).fetchone()
    if row is None:
        raise DialogNotFound()
    return Dialog.model_validate(row)


def read_dialog(caller: Identity, dialog_id: UUID) -> DialogDetail:
    with connect() as db:
        dialog = owned_dialog(db, caller, dialog_id)
        rows = db.execute("SELECT * FROM assistant.requests WHERE dialog_id = %s ORDER BY sequence", (dialog_id,)).fetchall()
    messages = []
    for row in rows:
        messages.append(Message(request_id=row["request_id"], role="user", content=row["user_message"]))
        if row["assistant_message"] is not None:
            messages.append(Message(request_id=row["request_id"], role="assistant", content=row["assistant_message"]))
    return DialogDetail(**dialog.model_dump(), messages=messages, requests=[DialogRequest.model_validate(row) for row in rows])


@contextmanager
def conversation(caller: Identity, dialog_id: UUID):
    with connect() as db:
        db.autocommit = True
        owned_dialog(db, caller, dialog_id)
        lock = db.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 307897145)) AS locked", (str(dialog_id),),
        ).fetchone()
        if not lock["locked"]:
            raise DialogBusy()
        # The session lock stays held across generation. Closing the connection releases it.
        db.execute(
            "UPDATE assistant.requests SET state = 'error', finished_at = now() WHERE dialog_id = %s AND state = 'running'",
            (dialog_id,),
        )
        yield db


def replay_request(db, dialog_id: UUID, message: str, key: str | None) -> dict | None:
    if key is None:
        return None
    row = db.execute(
        """SELECT request_id, state, result, user_message, agent_profile, config_revision FROM assistant.requests
           WHERE dialog_id = %s AND idempotency_key = %s""", (dialog_id, key),
    ).fetchone()
    if row and row["user_message"] != message:
        raise RequestKeyConflict("Idempotency key already used with a different message")
    return row


def begin_request(db, dialog_id: UUID, message: str, key: str | None = None, *,
                  agent_profile: str | None = None, config_revision: str | None = None) -> UUID:
    request_id = uuid4()
    db.execute(
        """INSERT INTO assistant.requests (request_id, dialog_id, state, user_message, idempotency_key, agent_profile, config_revision)
           VALUES (%s, %s, 'running', %s, %s, %s, %s)""", (request_id, dialog_id, message, key, agent_profile, config_revision),
    )
    return request_id


def finish_request(db, request_id: UUID, state: str, answer: str | None = None, memory_refs: Sequence[dict] = (),
                   result: dict | None = None) -> None:
    db.execute(
        """UPDATE assistant.requests SET state = %s, assistant_message = %s, memory_refs = %s, result = %s, finished_at = now()
           WHERE request_id = %s AND state = 'running'""",
        (state, answer if state == "completed" else None, Jsonb(list(memory_refs)),
         Jsonb(result) if result is not None else None, request_id),
    )


def latest_proposal_id(db, dialog_id: UUID) -> UUID | None:
    row = db.execute(
        """SELECT result->'proposal'->>'proposal_id' AS proposal_id FROM assistant.requests
           WHERE dialog_id = %s AND state = 'completed' AND result->'proposal'->>'proposal_id' IS NOT NULL
           ORDER BY sequence DESC LIMIT 1""",
        (dialog_id,),
    ).fetchone()
    return UUID(row["proposal_id"]) if row else None


def history_context(db, caller: Identity, dialog_id: UUID) -> tuple[list[dict[str, str]], list[dict]]:
    rows = db.execute(
        """SELECT r.user_message, r.assistant_message, r.memory_refs FROM assistant.requests AS r
           WHERE r.dialog_id = %s AND r.state = 'completed' AND NOT EXISTS (
               SELECT 1 FROM jsonb_to_recordset(r.memory_refs) AS ref(memory_id uuid, version int)
               WHERE NOT EXISTS (
                   SELECT 1 FROM assistant.memory_facts AS f
                   WHERE f.memory_id = ref.memory_id AND f.version = ref.version AND f.deleted_at IS NULL
                     AND f.tenant_id = %s AND f.user_id = %s
               )
           ) ORDER BY r.sequence DESC LIMIT %s""",
        (dialog_id, *caller.owner, int(os.environ["HISTORY_TURNS"])),
    ).fetchall()
    budget = int(os.environ["HISTORY_CONTEXT_CHARS"])
    turns = []
    refs = []
    for row in rows:
        size = len(row["user_message"]) + len(row["assistant_message"])
        if size > budget:
            break
        budget -= size
        turns.append({"user": row["user_message"], "assistant": row["assistant_message"]})
        refs.extend(row["memory_refs"])
    return list(reversed(turns)), refs
