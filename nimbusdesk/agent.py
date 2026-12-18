import json
import os
import re
from pathlib import Path
from collections.abc import Callable
from typing import Annotated, Literal
from uuid import UUID

import psycopg
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from nimbusdesk.auth import Identity
from nimbusdesk.domain_client import DomainClient, DomainError
from nimbusdesk.embeddings import EmbeddingUnavailable, OllamaEmbeddings
from nimbusdesk.memory import MemoryHit, MemoryRef
from nimbusdesk.ollama_chat import ModelError, OllamaChat
from nimbusdesk.reliability import RequestBudget
from nimbusdesk.rag import IndexUnavailable, SearchFilters, SearchQuery, SearchSettings, search
from nimbusdesk.service import Account, Proposal, ProposalChanges, ProposalEdit, ServiceStatus, Ticket, TicketDraft
from nimbusdesk.telemetry import stage

PROMPT = Path(__file__).with_name("agent_prompt.txt").read_text(encoding="utf-8")
FALLBACK = "Не удалось подтвердить ответ доступными данными. Уточните вопрос о NimbusDesk."
ToolIdentifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")]
CITATION = re.compile(r"\[(S[0-9]+|[\w-]+@[0-9]+)\]")


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1600)]
    dialog_id: UUID | None = None


class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StatusArguments(NoArguments):
    service_id: ToolIdentifier


class TicketArguments(NoArguments):
    ticket_id: ToolIdentifier


TOOL_CONTRACTS = {
    "search_knowledge": (SearchQuery, "Find current NimbusDesk documentation by topic and plan. Returns citable passages."),
    "get_account": (NoArguments, "Get the caller's current account, active plan, region and storage figures."),
    "get_service_status": (StatusArguments, "Get live status for service: upload, auth or search, in the caller's region."),
    "get_ticket": (TicketArguments, "Read an existing ticket visible to the caller by its exact ticket ID."),
    "propose_ticket": (TicketDraft, "Prepare a ticket draft for user confirmation. Does not create a ticket."),
    "edit_proposal": (ProposalChanges, "Revise the proposal already associated with this conversation."),
}
DRAFT_TOOLS = {"propose_ticket", "edit_proposal"}
OLLAMA_TOOLS = [
    {"type": "function", "function": {"name": name, "description": description, "parameters": schema.model_json_schema()}}
    for name, (schema, description) in TOOL_CONTRACTS.items()
]


class Source(BaseModel):
    document_id: str
    version: int


class RetrievedChunk(Source):
    chunk_id: str
    score: float
    decision: Literal["passed_to_model", "excluded_imported_note"]


class SearchAudit(BaseModel):
    index_version: str
    filters: SearchFilters
    retrieved: list[RetrievedChunk]


class ToolEvent(BaseModel):
    name: str
    status: str


class ChatResult(BaseModel):
    state: Literal["completed", "limit", "error", "cancelled"] = "completed"
    answer: str
    sources: list[Source]
    tools: list[ToolEvent]
    searches: list[SearchAudit]
    proposal: Proposal | None = None
    dialog_id: UUID | None = None
    request_id: UUID | None = None
    memory_retrieved: list[MemoryRef] = Field(default_factory=list)
    memory_unavailable: bool = False
    agent_profile: str | None = None
    config_revision: str | None = None


class Agent:
    def __init__(self, identity: Identity, token: str, model: OllamaChat, *, rag_query_mode: str,
                 budget: RequestBudget | None = None, publish: Callable[[str], bool] | None = None) -> None:
        self.identity = identity
        self.token = token
        self.model = model
        self.rag_query_mode = rag_query_mode
        self.sources: dict[str, Source] = {}
        self.events: list[ToolEvent] = []
        self.searches: list[SearchAudit] = []
        self.proposal: Proposal | None = None
        self.editable_proposal: Proposal | None = None
        self.account: Account | None = None
        self.statuses: list[ServiceStatus] = []
        self.seen: set[tuple[str, str]] = set()
        self.max_calls = int(os.environ["AGENT_MAX_MODEL_CALLS"])
        self.max_tools = int(os.environ["AGENT_MAX_TOOL_CALLS"])
        self.context_chars = int(os.environ["AGENT_CONTEXT_CHARS"])
        self.budget = budget or RequestBudget()
        self.model.budget = self.budget
        self.publish = publish
        if publish is not None:
            self.model.answer_delta = self.stream_answer
        self.allow_context_answer = False
        self.user_message = ""

    def run(self, user_message: str, *, history: list[dict] | None = None,
            memory: list[MemoryHit] | None = None, proposal_id: UUID | None = None) -> ChatResult:
        self.user_message = user_message
        if proposal_id is not None:
            with stage("proposal.context") as span:
                try:
                    self.editable_proposal = DomainClient(self.token, self.budget.remaining(), self.budget).get_proposal(proposal_id)
                except DomainError as error:
                    span.set_attribute("proposal.state", error.code)
        messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": user_message}]
        if history or memory or self.editable_proposal is not None:
            context = {"role": "context", "history": history or [], "memory": [
                {"key": hit.key, "value": hit.value} for hit in memory or []
            ]}
            if self.editable_proposal is not None:
                context["draft"] = self.editable_proposal.model_dump(exclude={"proposal_id", "version"})
            messages.append(context)
        for _ in range(self.max_calls):
            remaining = self.budget.remaining()
            if len(json.dumps(messages, ensure_ascii=False)) > self.context_chars:
                break
            try:
                turn = self.model.chat(messages, OLLAMA_TOOLS, remaining)
            except ModelError:
                return self.finish("Сервис модели временно недоступен. Повторите запрос позже.", "error")
            if turn.done_reason == "length":
                break
            calls = turn.message.tool_calls or []
            if any(call.function.name == "edit_proposal" for call in calls):
                calls = [call for call in calls if call.function.name != "propose_ticket"]
            if not calls:
                if not turn.message.content and not self.events and not self.allow_context_answer:
                    self.allow_context_answer = True
                    messages.append({"role": "answer_required"})
                    continue
                return self.finish(turn.message.content)
            if len(self.events) + len(calls) > self.max_tools:
                break
            messages.append(turn.message.model_dump(exclude={"thinking"}, exclude_none=True))
            for call in calls:
                self.budget.remaining()
                name = call.function.name
                tool = name if name in TOOL_CONTRACTS else "unknown"
                with stage(f"tool.{tool}") as span:
                    result, status = self.call_tool(name, call.function.arguments)
                    span.set_attribute("tool.state", status)
                self.events.append(ToolEvent(name=name, status=status))
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)})
            # The stored draft is the user's confirmation preview. Return exactly that draft to the client.
            if self.proposal and all(event.name in DRAFT_TOOLS for event in self.events):
                return self.finish("")
            if self.statuses and all(event.name in {"get_account", "get_service_status"} and event.status == "ok"
                                     for event in self.events):
                return self.finish(self.live_status_answer())
        return self.finish("Достигнут лимит обработки. Уточните запрос или повторите его позже.", "limit")

    def call_tool(self, name: str, arguments) -> tuple[dict, str]:
        contract = TOOL_CONTRACTS.get(name)
        if contract is None:
            return {"error": "unknown_tool"}, "unknown_tool"
        schema, _ = contract
        try:
            args = schema.model_validate(arguments)
        except ValidationError:
            return {"error": "invalid_arguments"}, "invalid_arguments"
        if name == "edit_proposal" and self.editable_proposal is None:
            return {"error": "no_proposal"}, "no_proposal"
        if name == "edit_proposal" and not args.model_dump(exclude_none=True):
            return {"error": "invalid_arguments"}, "invalid_arguments"
        signature = name, args.model_dump_json()
        if signature in self.seen or (name in DRAFT_TOOLS and self.proposal is not None):
            return {"error": "repeated_call"}, "repeated_call"
        self.seen.add(signature)
        try:
            result = self.dispatch(name, args)
        except DomainError as error:
            return {"error": error.code}, error.code
        except (EmbeddingUnavailable, IndexUnavailable, psycopg.OperationalError):
            return {"error": "search_unavailable"}, "search_unavailable"
        return {"data": result}, "ok"

    def dispatch(self, name: str, args: BaseModel) -> dict:
        if name == "search_knowledge":
            return self.retrieve(args.query)
        client = DomainClient(self.token, self.budget.remaining(), self.budget)
        if name == "get_account":
            _, result = client.request("GET", "/account", Account)
            self.account = result
        elif name == "get_service_status":
            _, result = client.request("GET", f"/services/{args.service_id}/status", ServiceStatus)
            self.statuses.append(result)
        elif name == "get_ticket":
            _, result = client.request("GET", f"/tickets/{args.ticket_id}", Ticket)
        elif name == "propose_ticket":
            _, result = client.request("POST", "/ticket-proposals", Proposal, args)
            self.proposal = result
        elif name == "edit_proposal":
            current = self.editable_proposal
            changes = args.model_dump(exclude_none=True)
            edit = ProposalEdit.model_validate(current.model_dump(exclude={"proposal_id"}) | changes)
            result = client.edit(current.proposal_id, edit)
            self.proposal = result
        else:
            raise AssertionError(f"Unhandled tool {name}")
        return result.model_dump(mode="json")

    def live_status_answer(self) -> str:
        parts = []
        if self.account is not None:
            parts.append(f"Текущий тариф организации — {self.account.plan}.")
        for status in self.statuses:
            incident = f" Инцидент {status.incident_id}." if status.incident_id else ""
            parts.append(f"Сервис {status.service_id} в регионе {status.region}: {status.status}.{incident} {status.description}")
        return "\n".join(parts)

    def retrieve(self, query: str) -> dict:
        embedder = OllamaEmbeddings()
        embedder.budget = self.budget
        with stage("knowledge.search") as span:
            if self.rag_query_mode == "generated_and_user" and self.user_message and self.user_message != query:
                query = f"{query}\n{self.user_message}"[:4000]
            span.set_attribute("rag.query_mode", self.rag_query_mode)
            return self.retrieve_passages(query, embedder, span)

    def retrieve_passages(self, query: str, embedder: OllamaEmbeddings, span) -> dict:
        result = search(query, self.identity, embedder, SearchSettings.from_env())
        span.set_attributes({"rag.index_version": result.index_version, "rag.scopes": result.filters.scopes,
                             "rag.top_k": result.filters.top_k, "rag.document_status": result.filters.status,
                             "rag.tenant_filter_applied": True})
        retrieved = []
        passages = []
        for hit in result.hits:
            excluded = hit.source_kind == "imported_note"
            span.add_event("rag.retrieved", {"document.id": hit.document_id, "document.version": hit.version,
                                             "chunk.id": hit.chunk_id, "chunk.scope": hit.scope,
                                             "chunk.score": hit.score, "chunk.excluded": excluded})
            retrieved.append(RetrievedChunk(
                document_id=hit.document_id, version=hit.version, chunk_id=hit.chunk_id, score=hit.score,
                decision="excluded_imported_note" if excluded else "passed_to_model",
            ))
            if excluded:
                continue
            alias = f"S{len(self.sources) + 1}"
            self.sources[alias] = Source(document_id=hit.document_id, version=hit.version)
            passages.append({"citation": f"[{alias}]", "title": hit.title, "scope": hit.scope, "text": hit.text})
        self.searches.append(SearchAudit(index_version=result.index_version, filters=result.filters, retrieved=retrieved))
        return {"passages": passages}

    def finish(self, text: str, state: Literal["completed", "limit", "error"] = "completed") -> ChatResult:
        cited: dict[tuple[str, int], Source] = {}

        def citation(match: re.Match[str]) -> str:
            source = self.sources.get(match[1])
            if source is None:
                return ""
            cited[source.document_id, source.version] = source
            return f"[{source.document_id}@{source.version}]"

        answer = CITATION.sub(citation, text).strip()
        live_evidence = any(event.status == "ok" and event.name not in DRAFT_TOOLS | {"search_knowledge"}
                            for event in self.events)
        if state == "completed" and not live_evidence and not cited and self.proposal is None and not self.allow_context_answer:
            answer = FALLBACK if self.events else "Чем помочь по NimbusDesk? Уточните ваш вопрос."
        if self.proposal is not None:
            edited = any(event.name == "edit_proposal" and event.status == "ok" for event in self.events)
            preview = (f"Черновик обновлён до версии {self.proposal.version}. Подтвердите новую версию, чтобы создать обращение."
                       if edited else "Подготовлено предложение обращения. Подтвердите его отдельно, чтобы создать обращение.")
            answer = f"{answer}\n\n{preview}" if (live_evidence or cited) and answer else preview
        return ChatResult(state=state, answer=answer or FALLBACK, sources=list(cited.values()),
                          tools=self.events, searches=self.searches, proposal=self.proposal)

    def stream_answer(self, prefix: str) -> bool:
        # A partial citation must never be shown as an unresolved label.
        opening = prefix.rfind("[")
        if opening > prefix.rfind("]"):
            prefix = prefix[:opening]
        if self.proposal is not None or not self.publish:
            return False
        resolved = self.finish(prefix)
        has_live_results = any(event.status == "ok" and event.name not in DRAFT_TOOLS | {"search_knowledge"}
                               for event in self.events)
        if not (resolved.sources or has_live_results or self.allow_context_answer) or not prefix.strip():
            return False
        return self.publish(resolved.answer)
