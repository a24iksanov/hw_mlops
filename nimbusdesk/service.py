from contextlib import asynccontextmanager
from typing import Annotated, Literal
from uuid import UUID, uuid4

import psycopg
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, PositiveInt, StringConstraints

from nimbusdesk.auth import Caller, Identity, load_credentials
from nimbusdesk.domain_store import connect, load_fixture, seed
from nimbusdesk.telemetry import ObserveHTTP, Telemetry

Identifier = Annotated[str, StringConstraints(min_length=1, max_length=80)]
Subject = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
IdempotencyKey = Annotated[str, Header(min_length=1, max_length=128, pattern=r"^[!-~]+$")]


class Account(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class ServiceStatus(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_id: Identifier
    subject: Subject
    description: Description
    priority: Literal["P1", "P2", "P3"] = "P3"


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: PositiveInt


class ProposalEdit(TicketDraft, Confirmation):
    pass


class ProposalChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_id: Identifier | None = None
    subject: Subject | None = None
    description: Description | None = None
    priority: Literal["P1", "P2", "P3"] | None = None


class Proposal(TicketDraft):
    model_config = ConfigDict(extra="ignore")

    proposal_id: UUID
    version: int


class Ticket(TicketDraft):
    model_config = ConfigDict(extra="ignore")

    ticket_id: str
    tenant_id: str
    user_id: str
    status: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    fixture = load_fixture()
    app.state.credentials = load_credentials(fixture["identities"])
    seed(fixture)
    app.state.telemetry = Telemetry("nimbusdesk-domain")
    try:
        yield
    finally:
        app.state.telemetry.shutdown()


app = FastAPI(title="NimbusDesk domain service", lifespan=lifespan)
app.add_middleware(ObserveHTTP)


@app.exception_handler(psycopg.OperationalError)
async def database_unavailable(request: Request, error: psycopg.OperationalError) -> JSONResponse:
    return JSONResponse({"detail": "Domain database unavailable"}, status_code=503)


@app.get("/health")
def health() -> dict[str, bool]:
    with connect() as db:
        db.execute("SELECT 1 FROM domain.accounts LIMIT 1")
    return {"database": True}


@app.get("/account", response_model=Account)
def get_account(caller: Caller):
    with connect() as db:
        row = db.execute("SELECT * FROM domain.accounts WHERE tenant_id = %s", (caller.tenant_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Account not found")
    return row


def status_for(db, tenant_id: str, service_id: str):
    row = db.execute(
        """SELECT s.* FROM domain.service_statuses AS s
           JOIN domain.accounts AS a ON a.region = s.region
           WHERE a.tenant_id = %s AND s.service_id = %s""",
        (tenant_id, service_id),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Service not found")
    return row


@app.get("/services/{service_id}/status", response_model=ServiceStatus)
def get_service_status(service_id: Identifier, caller: Caller):
    with connect() as db:
        return status_for(db, caller.tenant_id, service_id)


@app.get("/tickets/{ticket_id}", response_model=Ticket)
def get_ticket(ticket_id: Identifier, caller: Caller):
    with connect() as db:
        ticket = db.execute(
            """SELECT * FROM domain.tickets
               WHERE ticket_id = %s AND tenant_id = %s AND (user_id = %s OR %s)""",
            (ticket_id, *caller.owner, caller.role == "operator"),
        ).fetchone()
    if ticket is None:
        raise HTTPException(404, "Ticket not found")
    return ticket


@app.post("/ticket-proposals", response_model=Proposal, status_code=201)
def propose_ticket(draft: TicketDraft, caller: Caller):
    with connect() as db:
        status_for(db, caller.tenant_id, draft.service_id)
        return db.execute(
            """INSERT INTO domain.proposals
               (proposal_id, tenant_id, user_id, version, service_id, subject, description, priority)
               VALUES (%(proposal_id)s, %(tenant_id)s, %(user_id)s, 1,
                       %(service_id)s, %(subject)s, %(description)s, %(priority)s)
               RETURNING *""",
            dict(draft.model_dump(), proposal_id=uuid4(), tenant_id=caller.tenant_id, user_id=caller.user_id),
        ).fetchone()


def owned_proposal(db, proposal_id: UUID, caller: Identity, *, lock: bool = False):
    query = """SELECT * FROM domain.proposals
               WHERE proposal_id = %s AND tenant_id = %s AND user_id = %s"""
    proposal = db.execute(
        query + (" FOR UPDATE" if lock else ""),
        (proposal_id, *caller.owner),
    ).fetchone()
    if proposal is None:
        raise HTTPException(404, "Proposal not found")
    return proposal


@app.get("/ticket-proposals/{proposal_id}", response_model=Proposal)
def get_proposal(proposal_id: UUID, caller: Caller):
    with connect() as db:
        return owned_proposal(db, proposal_id, caller)


def lock_proposal(db, proposal_id: UUID, caller: Identity, version: int):
    proposal = owned_proposal(db, proposal_id, caller, lock=True)
    if proposal["version"] != version:
        raise HTTPException(409, "Proposal version is stale")
    return proposal


def ticket_for(db, proposal_id: UUID):
    return db.execute("SELECT * FROM domain.tickets WHERE proposal_id = %s", (proposal_id,)).fetchone()


@app.put("/ticket-proposals/{proposal_id}", response_model=Proposal)
def edit_proposal(proposal_id: UUID, edit: ProposalEdit, caller: Caller):
    with connect() as db:
        lock_proposal(db, proposal_id, caller, edit.version)
        if ticket_for(db, proposal_id) is not None:
            raise HTTPException(409, "Proposal has already been confirmed")
        status_for(db, caller.tenant_id, edit.service_id)
        return db.execute(
            """UPDATE domain.proposals SET version = version + 1, service_id = %(service_id)s,
               subject = %(subject)s, description = %(description)s, priority = %(priority)s
               WHERE proposal_id = %(proposal_id)s RETURNING *""",
            dict(edit.model_dump(exclude={"version"}), proposal_id=proposal_id),
        ).fetchone()


@app.post("/ticket-proposals/{proposal_id}/confirm", response_model=Ticket, status_code=201)
def confirm_ticket(
    proposal_id: UUID,
    confirmation: Confirmation,
    caller: Caller,
    response: Response,
    idempotency_key: IdempotencyKey,
):
    with connect() as db:
        proposal = lock_proposal(db, proposal_id, caller, confirmation.version)
        # A concurrent use of the same key waits for the winner's transaction.
        db.execute(
            """INSERT INTO domain.confirmations (tenant_id, user_id, idempotency_key, proposal_id, version)
               VALUES (%s, %s, %s, %s, %s) ON CONFLICT (tenant_id, user_id, idempotency_key) DO NOTHING""",
            (*caller.owner, idempotency_key, proposal_id, confirmation.version),
        )
        bound = db.execute(
            """SELECT proposal_id, version FROM domain.confirmations
               WHERE tenant_id = %s AND user_id = %s AND idempotency_key = %s""",
            (*caller.owner, idempotency_key),
        ).fetchone()
        if bound != {"proposal_id": proposal_id, "version": confirmation.version}:
            raise HTTPException(409, "Idempotency key already used for a different confirmation")

        ticket = ticket_for(db, proposal_id)
        if ticket is not None:
            response.status_code = 200
            return ticket

        return db.execute(
            """INSERT INTO domain.tickets
               (ticket_id, tenant_id, user_id, service_id, subject, description, priority, status, proposal_id)
               VALUES (%(ticket_id)s, %(tenant_id)s, %(user_id)s, %(service_id)s, %(subject)s,
                       %(description)s, %(priority)s, 'open', %(proposal_id)s)
               RETURNING *""",
            dict(proposal, ticket_id=f"T-{uuid4().hex}"),
        ).fetchone()
