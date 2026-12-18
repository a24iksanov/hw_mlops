CREATE SCHEMA IF NOT EXISTS rag;

CREATE TABLE IF NOT EXISTS rag.index_state (
    singleton boolean PRIMARY KEY CHECK (singleton),
    index_version text NOT NULL,
    model_digest text NOT NULL
);

CREATE TABLE IF NOT EXISTS rag.documents (
    document_id text NOT NULL,
    version integer NOT NULL CHECK (version > 0),
    title text NOT NULL,
    body text NOT NULL,
    scope text NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
    status text NOT NULL CHECK (status IN ('current', 'obsolete')),
    tenant_id text,
    source_kind text NOT NULL,
    PRIMARY KEY (document_id, version),
    CHECK ((scope = 'public') = (tenant_id IS NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS one_current_rag_version
    ON rag.documents (document_id) WHERE status = 'current';

CREATE TABLE IF NOT EXISTS rag.chunks (
    document_id text NOT NULL,
    version integer NOT NULL,
    ordinal integer NOT NULL,
    start_char integer NOT NULL,
    end_char integer NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (document_id, version, ordinal),
    FOREIGN KEY (document_id, version) REFERENCES rag.documents (document_id, version) ON DELETE CASCADE,
    CHECK (start_char >= 0 AND end_char > start_char)
);
