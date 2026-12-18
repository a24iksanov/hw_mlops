import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import psycopg
from pydantic import BaseModel, ConfigDict, PositiveInt, StringConstraints, model_validator

from nimbusdesk.auth import Identity
from nimbusdesk.domain_store import connect
from nimbusdesk.embeddings import EmbeddingUnavailable, OllamaEmbeddings


class IndexUnavailable(RuntimeError):
    pass


class Document(BaseModel):
    document_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]
    version: PositiveInt
    title: str
    text: Annotated[str, StringConstraints(min_length=1)]
    scope: Literal["public", "tenant", "operator"]
    status: Literal["current", "obsolete"]
    tenant_id: str | None = None
    source_kind: str

    @model_validator(mode="after")
    def check_scope(self):
        if not self.text.strip():
            raise ValueError("Document text is blank")
        if (self.scope == "public" and self.tenant_id is not None) or (self.scope != "public" and not self.tenant_id):
            raise ValueError("Restricted documents require a tenant and public documents omit it")
        return self


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class SearchHit(BaseModel):
    document_id: str
    version: int
    chunk_id: str
    title: str
    text: str
    start_char: int
    end_char: int
    scope: str
    source_kind: str
    score: float


class SearchFilters(BaseModel):
    status: Literal["current"] = "current"
    tenant_id: str
    scopes: list[str]
    top_k: int


class SearchResult(BaseModel):
    index_version: str
    filters: SearchFilters
    hits: list[SearchHit]


@dataclass(frozen=True)
class SearchSettings:
    chunk_chars: int
    overlap: int
    top_k: int

    @classmethod
    def from_env(cls):
        settings = cls(int(os.environ["RAG_CHUNK_CHARS"]), int(os.environ["RAG_CHUNK_OVERLAP"]), int(os.environ["RAG_TOP_K"]))
        if not (0 <= settings.overlap < settings.chunk_chars // 2 and 1 <= settings.top_k <= 100):
            raise ValueError("Invalid RAG chunk size, overlap or top-k")
        return settings


def load_documents(path: Path) -> list[Document]:
    documents = []
    versions = set()
    current = set()
    with path.open(encoding="utf-8") as source:
        for line_num, line in enumerate(source, 1):
            if not line.strip():
                continue
            document = Document.model_validate_json(line)
            key = document.document_id, document.version
            if key in versions or (document.status == "current" and document.document_id in current):
                raise ValueError(f"Duplicate version or active document in {path}:{line_num}: {key}")
            versions.add(key)
            if document.status == "current":
                current.add(document.document_id)
            documents.append(document)
    if not documents:
        raise ValueError("The corpus is empty")
    return sorted(documents, key=lambda doc: (doc.document_id, doc.version))


def chunk_spans(text: str, settings: SearchSettings):
    start = 0
    while start < len(text):
        end = min(start + settings.chunk_chars, len(text))
        if end < len(text):
            midpoint = start + settings.chunk_chars // 2
            boundary = max(text.rfind(" ", midpoint, end), text.rfind("\n", midpoint, end))
            if boundary != -1:
                end = boundary + 1
        yield start, end
        if end == len(text):
            break
        start = end - settings.overlap


def initialize() -> None:
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(307897143)")
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute(Path(__file__).with_name("rag_schema.sql").read_text(encoding="utf-8"))


def rebuild(path: Path, embedder: OllamaEmbeddings, settings: SearchSettings) -> dict:
    documents = load_documents(path)
    model_digest = embedder.digest()
    index_input = {
        "format": 1,
        "documents": [document.model_dump() for document in documents],
        "model": embedder.model,
        "model_digest": model_digest,
        "dimensions": embedder.dimensions,
        "chunk_chars": settings.chunk_chars,
        "overlap": settings.overlap,
    }
    index_version = hashlib.sha256(json.dumps(index_input, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    spans = [
        (document, ordinal, start, end)
        for document in documents
        for ordinal, (start, end) in enumerate(chunk_spans(document.text, settings))
    ]
    with connect() as db, db.cursor() as cursor:
        # Serialize snapshot rebuilds. Readers keep seeing the committed snapshot while we embed.
        cursor.execute("SELECT pg_advisory_xact_lock(307897143)")
        state = cursor.execute("SELECT index_version FROM rag.index_state").fetchone()
        changed = not state or state["index_version"] != index_version
        if changed:
            vectors = []
            passages = [f"{doc.title}\n{doc.text[start:end]}" for doc, _, start, end in spans]
            for offset in range(0, len(passages), 12):
                vectors.extend(embedder.embed(passages[offset:offset + 12]))
            if embedder.digest() != model_digest:
                raise EmbeddingUnavailable("Ollama changed the embedding model during indexing")
            cursor.execute("DELETE FROM rag.documents")
            cursor.executemany(
                """INSERT INTO rag.documents (document_id, version, title, body, scope, status, tenant_id, source_kind)
                   VALUES (%(document_id)s, %(version)s, %(title)s, %(text)s, %(scope)s,
                           %(status)s, %(tenant_id)s, %(source_kind)s)""",
                index_input["documents"],
            )
            cursor.executemany(
                """INSERT INTO rag.chunks (document_id, version, ordinal, start_char, end_char, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s::vector)""",
                [(doc.document_id, doc.version, ordinal, start, end, json.dumps(vector, allow_nan=False))
                 for (doc, ordinal, start, end), vector in zip(spans, vectors, strict=True)],
            )
            cursor.execute(
                """INSERT INTO rag.index_state VALUES (true, %s, %s) ON CONFLICT (singleton) DO UPDATE
                   SET index_version = excluded.index_version, model_digest = excluded.model_digest""",
                (index_version, model_digest),
            )
    return {"index_version": index_version, "documents": len(documents), "chunks": len(spans), "changed": changed}


def search(query: str, caller: Identity, embedder: OllamaEmbeddings, settings: SearchSettings) -> SearchResult:
    scopes = ["public", "tenant"]
    if caller.role == "operator":
        scopes.append("operator")
    filters = SearchFilters(tenant_id=caller.tenant_id, scopes=scopes, top_k=settings.top_k)
    model_digest = embedder.digest()
    vector, = embedder.embed([query])
    if embedder.digest() != model_digest:
        raise EmbeddingUnavailable("Ollama changed the embedding model during search")

    # One SQL snapshot keeps the reported revision consistent with the retrieved chunks.
    with connect() as db:
        rows = db.execute(
            """SELECT s.index_version, s.model_digest, hits.*
               FROM rag.index_state AS s
               LEFT JOIN LATERAL (
                   SELECT d.document_id, d.version, d.title, d.scope, d.source_kind,
                          c.ordinal, c.start_char, c.end_char,
                          substr(d.body, c.start_char + 1, c.end_char - c.start_char) AS text,
                          1 - (c.embedding <=> %(query)s::vector) AS score
                   FROM rag.documents AS d JOIN rag.chunks AS c USING (document_id, version)
                   WHERE s.model_digest = %(digest)s AND d.status = 'current'
                     AND d.scope = ANY(%(scopes)s)
                     AND (d.scope = 'public' OR d.tenant_id = %(tenant)s)
                   ORDER BY score DESC, d.document_id, c.ordinal
                   LIMIT %(top_k)s
               ) AS hits ON true""",
            {"query": json.dumps(vector, allow_nan=False), "digest": model_digest,
             "scopes": scopes, "tenant": caller.tenant_id, "top_k": settings.top_k},
        ).fetchall()
    if not rows or rows[0]["model_digest"] != model_digest:
        raise IndexUnavailable("Search index unavailable for this embedding model. Run make index.")
    hits = [SearchHit(**row, chunk_id=f"{row['document_id']}@{row['version']}:{row['ordinal']}")
            for row in rows if row["document_id"] is not None]
    return SearchResult(index_version=rows[0]["index_version"], filters=filters, hits=hits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a complete NimbusDesk corpus snapshot")
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    try:
        initialize()
        print(json.dumps(rebuild(args.corpus, OllamaEmbeddings(), SearchSettings.from_env())))
    except (OSError, ValueError, EmbeddingUnavailable, psycopg.Error) as error:
        sys.exit(f"index: {error}")


if __name__ == "__main__":
    main()
