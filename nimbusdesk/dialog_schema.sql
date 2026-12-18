CREATE SCHEMA IF NOT EXISTS assistant;

CREATE TABLE IF NOT EXISTS assistant.dialogs (
    dialog_id uuid PRIMARY KEY,
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS dialogs_by_owner ON assistant.dialogs (tenant_id, user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS assistant.requests (
    request_id uuid PRIMARY KEY,
    dialog_id uuid NOT NULL REFERENCES assistant.dialogs (dialog_id),
    sequence bigint GENERATED ALWAYS AS IDENTITY,
    state text NOT NULL CHECK (state IN ('running', 'completed', 'limit', 'error', 'cancelled')),
    user_message text NOT NULL,
    assistant_message text,
    memory_refs jsonb NOT NULL DEFAULT '[]',
    created_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    CHECK ((state = 'completed') = (assistant_message IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS requests_by_dialog ON assistant.requests (dialog_id, sequence DESC);

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'assistant'
                   AND table_name = 'requests' AND column_name = 'idempotency_key') THEN
        ALTER TABLE assistant.requests ADD COLUMN idempotency_key text, ADD COLUMN result jsonb;
        ALTER TABLE assistant.requests DROP CONSTRAINT IF EXISTS requests_state_check;
        ALTER TABLE assistant.requests ADD CONSTRAINT requests_state_check
            CHECK (state IN ('running', 'completed', 'limit', 'error', 'cancelled'));
    END IF;
END $$;

CREATE UNIQUE INDEX IF NOT EXISTS request_idempotency ON assistant.requests (dialog_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

ALTER TABLE assistant.requests
    ADD COLUMN IF NOT EXISTS agent_profile text,
    ADD COLUMN IF NOT EXISTS config_revision text;

CREATE TABLE IF NOT EXISTS assistant.memory_facts (
    memory_id uuid PRIMARY KEY,
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    key text NOT NULL,
    value text,
    version integer NOT NULL CHECK (version > 0),
    deleted_at timestamptz,
    CHECK ((value IS NULL) = (deleted_at IS NOT NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS active_memory_key
    ON assistant.memory_facts (tenant_id, user_id, key) WHERE deleted_at IS NULL;

CREATE TABLE IF NOT EXISTS assistant.memory_vectors (
    memory_id uuid NOT NULL REFERENCES assistant.memory_facts (memory_id),
    version integer NOT NULL,
    model_digest text NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (memory_id, version, model_digest)
);
