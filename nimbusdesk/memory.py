import json
import os
import sys
from typing import Annotated
from uuid import UUID, uuid4

import psycopg
from pydantic import BaseModel, ConfigDict, PositiveInt, StringConstraints

from nimbusdesk.auth import Identity
from nimbusdesk.domain_store import connect
from nimbusdesk.embeddings import EmbeddingUnavailable, OllamaEmbeddings

MemoryKey = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
MemoryValue = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]


class MemoryNotFound(RuntimeError):
    pass


class MemoryConflict(RuntimeError):
    pass


class NewMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: MemoryKey
    value: MemoryValue


class MemoryEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: MemoryValue
    version: PositiveInt


class MemoryRef(BaseModel):
    memory_id: UUID
    version: int


class MemoryFact(MemoryRef):
    key: str
    value: str


class MemoryHit(MemoryFact):
    score: float


def owned_fact(db, caller: Identity, memory_id: UUID, *, lock: bool = False) -> MemoryFact:
    query = """SELECT * FROM assistant.memory_facts
               WHERE memory_id = %s AND tenant_id = %s AND user_id = %s AND deleted_at IS NULL"""
    row = db.execute(query + (" FOR UPDATE" if lock else ""), (memory_id, *caller.owner)).fetchone()
    if row is None:
        raise MemoryNotFound()
    return MemoryFact.model_validate(row)


def read_fact(caller: Identity, memory_id: UUID) -> MemoryFact:
    with connect() as db:
        return owned_fact(db, caller, memory_id)


def list_facts(caller: Identity) -> list[MemoryFact]:
    with connect() as db:
        rows = db.execute(
            """SELECT * FROM assistant.memory_facts WHERE tenant_id = %s AND user_id = %s AND deleted_at IS NULL
               ORDER BY key, memory_id""", caller.owner,
        ).fetchall()
    return [MemoryFact.model_validate(row) for row in rows]


def prepare_embedding(embedder: OllamaEmbeddings, text: str) -> tuple[str, str]:
    digest = embedder.digest()
    vector, = embedder.embed([text])
    if embedder.digest() != digest:
        raise EmbeddingUnavailable("Ollama changed the embedding model during memory operation")
    return digest, json.dumps(vector, allow_nan=False)


def fact_text(key: str, value: str) -> str:
    return f"{key.replace('_', ' ')}: {value}"


def save_vector(db, fact: MemoryFact, digest: str, vector: str) -> None:
    db.execute(
        "INSERT INTO assistant.memory_vectors VALUES (%s, %s, %s, %s::vector)",
        (fact.memory_id, fact.version, digest, vector),
    )


def create_fact(caller: Identity, draft: NewMemory, embedder: OllamaEmbeddings) -> MemoryFact:
    digest, vector = prepare_embedding(embedder, fact_text(draft.key, draft.value))
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock_shared(307897146)")
        row = db.execute(
            """INSERT INTO assistant.memory_facts (memory_id, tenant_id, user_id, key, value, version)
               VALUES (%s, %s, %s, %s, %s, 1)
               ON CONFLICT (tenant_id, user_id, key) WHERE deleted_at IS NULL DO NOTHING RETURNING *""",
            (uuid4(), *caller.owner, draft.key, draft.value),
        ).fetchone()
        if row is None:
            raise MemoryConflict("A memory with this key already exists")
        fact = MemoryFact.model_validate(row)
        save_vector(db, fact, digest, vector)
        return fact


def require_version(fact: MemoryFact, version: int) -> None:
    if fact.version != version:
        raise MemoryConflict("Memory version is stale")


def edit_fact(caller: Identity, memory_id: UUID, edit: MemoryEdit, embedder: OllamaEmbeddings) -> MemoryFact:
    initial = read_fact(caller, memory_id)
    require_version(initial, edit.version)
    digest, vector = prepare_embedding(embedder, fact_text(initial.key, edit.value))
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock_shared(307897146)")
        require_version(owned_fact(db, caller, memory_id, lock=True), edit.version)
        row = db.execute(
            "UPDATE assistant.memory_facts SET value = %s, version = version + 1 WHERE memory_id = %s RETURNING *",
            (edit.value, memory_id),
        ).fetchone()
        fact = MemoryFact.model_validate(row)
        db.execute("DELETE FROM assistant.memory_vectors WHERE memory_id = %s", (memory_id,))
        save_vector(db, fact, digest, vector)
        return fact


def delete_fact(caller: Identity, memory_id: UUID, version: int) -> None:
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock_shared(307897146)")
        require_version(owned_fact(db, caller, memory_id, lock=True), version)
        db.execute(
            """UPDATE assistant.memory_facts SET value = NULL, version = version + 1, deleted_at = now()
               WHERE memory_id = %s""", (memory_id,),
        )
        db.execute("DELETE FROM assistant.memory_vectors WHERE memory_id = %s", (memory_id,))


def retrieve_memory(caller: Identity, query: str, embedder: OllamaEmbeddings) -> list[MemoryHit]:
    with connect() as db:
        active = db.execute(
            "SELECT 1 FROM assistant.memory_facts WHERE tenant_id = %s AND user_id = %s AND deleted_at IS NULL LIMIT 1",
            caller.owner,
        ).fetchone()
    if active is None:
        return []
    digest, vector = prepare_embedding(embedder, query)
    with connect() as db:
        rows = db.execute(
            """SELECT f.memory_id, f.version, f.key, f.value, 1 - (v.embedding <=> %(query)s::vector) AS score
               FROM assistant.memory_facts AS f
               JOIN assistant.memory_vectors AS v ON v.memory_id = f.memory_id AND v.version = f.version
               WHERE f.tenant_id = %(tenant)s AND f.user_id = %(user)s AND f.deleted_at IS NULL
                 AND v.model_digest = %(digest)s AND 1 - (v.embedding <=> %(query)s::vector) >= %(min_score)s
               ORDER BY score DESC, f.memory_id LIMIT %(limit)s""",
            {"tenant": caller.tenant_id, "user": caller.user_id, "digest": digest, "query": vector,
             "limit": int(os.environ["MEMORY_TOP_K"]), "min_score": float(os.environ["MEMORY_MIN_SIMILARITY"])},
        ).fetchall()
    return [MemoryHit.model_validate(row) for row in rows]


def rebuild_vectors(embedder: OllamaEmbeddings) -> int:
    digest = embedder.digest()
    with connect() as db:
        # Rebuild from current facts while blocking memory writes, not searches.
        db.execute("SELECT pg_advisory_xact_lock(307897146)")
        facts = [MemoryFact.model_validate(row) for row in db.execute(
            "SELECT * FROM assistant.memory_facts WHERE deleted_at IS NULL ORDER BY memory_id"
        ).fetchall()]
        db.execute("DELETE FROM assistant.memory_vectors")
        for offset in range(0, len(facts), 12):
            batch = facts[offset:offset + 12]
            vectors = embedder.embed([fact_text(fact.key, fact.value) for fact in batch])
            for fact, vector in zip(batch, vectors, strict=True):
                save_vector(db, fact, digest, json.dumps(vector, allow_nan=False))
        if embedder.digest() != digest:
            raise EmbeddingUnavailable("Ollama changed the embedding model during memory rebuild")
        return len(facts)


if __name__ == "__main__":
    try:
        print(f"Rebuilt vectors for {rebuild_vectors(OllamaEmbeddings())} active memory facts")
    except (EmbeddingUnavailable, psycopg.Error) as error:
        sys.exit(f"memory rebuild: {error}")
