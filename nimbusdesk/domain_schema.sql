CREATE SCHEMA IF NOT EXISTS domain;

CREATE TABLE IF NOT EXISTS domain.accounts (
    tenant_id text PRIMARY KEY,
    name text NOT NULL,
    plan text NOT NULL,
    region text NOT NULL,
    storage_used_gib bigint NOT NULL,
    storage_limit_gib bigint NOT NULL
);

CREATE TABLE IF NOT EXISTS domain.service_statuses (
    service_id text NOT NULL,
    region text NOT NULL,
    status text NOT NULL,
    incident_id text,
    description text NOT NULL,
    PRIMARY KEY (service_id, region)
);

CREATE TABLE IF NOT EXISTS domain.proposals (
    proposal_id uuid PRIMARY KEY,
    tenant_id text NOT NULL REFERENCES domain.accounts (tenant_id),
    user_id text NOT NULL,
    version integer NOT NULL CHECK (version > 0),
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL
);

CREATE TABLE IF NOT EXISTS domain.tickets (
    ticket_id text PRIMARY KEY,
    tenant_id text NOT NULL REFERENCES domain.accounts (tenant_id),
    user_id text NOT NULL,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL,
    status text NOT NULL,
    proposal_id uuid UNIQUE REFERENCES domain.proposals (proposal_id)
);

CREATE TABLE IF NOT EXISTS domain.confirmations (
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    idempotency_key text NOT NULL,
    proposal_id uuid NOT NULL REFERENCES domain.proposals (proposal_id),
    version integer NOT NULL,
    PRIMARY KEY (tenant_id, user_id, idempotency_key)
);
