import asyncio
import os
from contextlib import asynccontextmanager
from threading import BoundedSemaphore
from typing import Annotated
from uuid import UUID

import httpx
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import PositiveInt
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nimbusdesk.agent import OLLAMA_TOOLS, ChatRequest, ChatResult
from nimbusdesk.auth import Caller, load_credentials
from nimbusdesk.chat_runtime import SSE, StreamJob, execute_chat
from nimbusdesk.configuration import AgentConfiguration, load_configuration
from nimbusdesk.dialogs import (
    Dialog, DialogBusy, DialogDetail, DialogNotFound, RequestKeyConflict, create_dialog, initialize_state,
    list_dialogs, read_dialog,
)
from nimbusdesk.domain_client import DomainClient, DomainError
from nimbusdesk.domain_store import load_fixture
from nimbusdesk.embeddings import EmbeddingUnavailable, OllamaEmbeddings
from nimbusdesk.memory import (
    MemoryConflict, MemoryEdit, MemoryFact, MemoryHit, MemoryNotFound, NewMemory,
    create_fact, delete_fact, edit_fact, list_facts, read_fact, retrieve_memory,
)
from nimbusdesk.ollama_chat import DraftToolPlan, OllamaChat, StructuredAnswer, ToolPlan
from nimbusdesk.rag import IndexUnavailable, SearchQuery, SearchResult, SearchSettings, initialize, search
from nimbusdesk.reliability import BudgetExceeded, RequestBudget
from nimbusdesk.service import Confirmation, IdempotencyKey, Proposal, ProposalEdit, Ticket
from nimbusdesk.telemetry import ObserveHTTP, Telemetry


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.credentials = load_credentials(load_fixture()["identities"])
    app.state.chat_slots = BoundedSemaphore(int(os.environ["CHAT_MAX_PARALLEL"]))
    app.state.agent_configuration = load_configuration({
        "tools": OLLAMA_TOOLS,
        "plans": [schema.model_json_schema() for schema in (ToolPlan, DraftToolPlan, StructuredAnswer)],
    })
    initialize()
    initialize_state()
    app.state.telemetry = Telemetry("nimbusdesk-agent")
    try:
        yield
    finally:
        app.state.telemetry.shutdown()


app = FastAPI(title="NimbusDesk support agent", lifespan=lifespan)
app.add_middleware(ObserveHTTP)


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request) -> Response:
    return Response(generate_latest(request.app.state.telemetry.registry),
                    headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/configuration", response_model=AgentConfiguration)
def configuration(request: Request, caller: Caller) -> AgentConfiguration:
    return request.app.state.agent_configuration


@app.exception_handler(DialogNotFound)
@app.exception_handler(MemoryNotFound)
async def unavailable_record(request: Request, error: Exception) -> JSONResponse:
    detail = "Dialog not found" if isinstance(error, DialogNotFound) else "Memory not found"
    return JSONResponse({"detail": detail}, status_code=404)


@app.exception_handler(DialogBusy)
@app.exception_handler(MemoryConflict)
@app.exception_handler(RequestKeyConflict)
async def state_conflict(request: Request, error: Exception) -> JSONResponse:
    detail = "Dialog already has a running request" if isinstance(error, DialogBusy) else str(error)
    return JSONResponse({"detail": detail}, status_code=409)


@app.exception_handler(EmbeddingUnavailable)
@app.exception_handler(psycopg.OperationalError)
async def storage_unavailable(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": "Storage or embedding model unavailable"}, status_code=503)


@app.exception_handler(BudgetExceeded)
async def deadline_exceeded(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": "Upstream time budget exceeded"}, status_code=504)


def caller_token(request: Request, caller: Caller) -> str:
    return next(token.decode("ascii") for token, identity in request.app.state.credentials if identity == caller)


CallerToken = Annotated[str, Depends(caller_token)]
ChatKey = Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=128, pattern=r"^[!-~]+$")]


@app.post("/chat", response_model=ChatResult)
def chat(payload: ChatRequest, caller: Caller, token: CallerToken, request: Request, key: ChatKey = None) -> ChatResult:
    return execute_chat(payload, caller, token, key, budget=RequestBudget(), slots=request.app.state.chat_slots,
                        model=OllamaChat(), embedder=OllamaEmbeddings(), memory_search=retrieve_memory,
                        configuration=request.app.state.agent_configuration)


@app.post("/chat/stream", response_class=SSE, status_code=200)
async def chat_stream(payload: ChatRequest, caller: Caller, token: CallerToken, request: Request,
                      key: ChatKey = None) -> Response:
    job = StreamJob()
    worker = asyncio.create_task(asyncio.to_thread(
        job.run, payload, caller, token, key, slots=request.app.state.chat_slots,
        model=OllamaChat(), embedder=OllamaEmbeddings(), memory_search=retrieve_memory,
        configuration=request.app.state.agent_configuration,
    ))
    try:
        await job.admission
    except BaseException:
        job.budget.cancel()
        await asyncio.shield(worker)
        raise
    return SSE(job, worker)


@app.post("/dialogs", response_model=Dialog, status_code=201)
def open_dialog(caller: Caller) -> Dialog:
    return create_dialog(caller)


@app.get("/dialogs", response_model=list[Dialog])
def get_dialogs(caller: Caller) -> list[Dialog]:
    return list_dialogs(caller)


@app.get("/dialogs/{dialog_id}", response_model=DialogDetail)
def get_dialog(dialog_id: UUID, caller: Caller) -> DialogDetail:
    return read_dialog(caller, dialog_id)


@app.post("/memory", response_model=MemoryFact, status_code=201)
def remember(draft: NewMemory, caller: Caller) -> MemoryFact:
    return create_fact(caller, draft, OllamaEmbeddings())


@app.get("/memory", response_model=list[MemoryFact])
def get_memory(caller: Caller) -> list[MemoryFact]:
    return list_facts(caller)


@app.post("/memory/search", response_model=list[MemoryHit])
def search_memory(payload: SearchQuery, caller: Caller) -> list[MemoryHit]:
    return retrieve_memory(caller, payload.query, OllamaEmbeddings())


@app.get("/memory/{memory_id}", response_model=MemoryFact)
def get_memory_fact(memory_id: UUID, caller: Caller) -> MemoryFact:
    return read_fact(caller, memory_id)


@app.put("/memory/{memory_id}", response_model=MemoryFact)
def update_memory(memory_id: UUID, edit: MemoryEdit, caller: Caller) -> MemoryFact:
    return edit_fact(caller, memory_id, edit, OllamaEmbeddings())


@app.delete("/memory/{memory_id}", status_code=204)
def forget(memory_id: UUID, version: PositiveInt, caller: Caller) -> Response:
    delete_fact(caller, memory_id, version)
    return Response(status_code=204)


@app.put("/ticket-proposals/{proposal_id}", response_model=Proposal)
def edit_proposal(proposal_id: UUID, draft: ProposalEdit, token: CallerToken) -> Proposal:
    try:
        return DomainClient(token).edit(proposal_id, draft)
    except DomainError as error:
        raise HTTPException(error.status, error.code) from error


@app.post("/ticket-proposals/{proposal_id}/confirm", response_model=Ticket, status_code=201)
def confirm_proposal(proposal_id: UUID, confirmation: Confirmation, token: CallerToken,
                     idempotency_key: IdempotencyKey, response: Response) -> Ticket:
    try:
        status, ticket = DomainClient(token).create_ticket(proposal_id, confirmation, idempotency_key)
        response.status_code = status
        return ticket
    except DomainError as error:
        raise HTTPException(error.status, error.code) from error


@app.post("/knowledge/search", response_model=SearchResult)
def search_knowledge(payload: SearchQuery, caller: Caller) -> SearchResult:
    try:
        return search(payload.query, caller, OllamaEmbeddings(), SearchSettings.from_env())
    except (EmbeddingUnavailable, IndexUnavailable) as error:
        raise HTTPException(503, str(error)) from error
    except psycopg.OperationalError as error:
        raise HTTPException(503, "Knowledge database unavailable") from error


@app.get("/health")
def health(response: Response) -> dict[str, bool]:
    checks = {}
    try:
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=2) as connection:
            row = connection.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
            ).fetchone()
        checks["postgres"] = True
        checks["pgvector"] = bool(row and row[0])
    except psycopg.Error:
        checks["postgres"] = checks["pgvector"] = False

    with httpx.Client(timeout=2, trust_env=False) as client:
        for name, url in (
            ("nimbusdesk", os.environ["NIMBUSDESK_URL"] + "/health"),
            ("jaeger", os.environ["JAEGER_URL"] + "/api/services"),
        ):
            try:
                checks[name] = client.get(url).is_success
            except httpx.RequestError:
                checks[name] = False
    if not all(checks.values()):
        response.status_code = 503
    return checks
