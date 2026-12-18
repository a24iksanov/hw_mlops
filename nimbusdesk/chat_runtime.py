import asyncio
import json
import logging
from threading import Event

from fastapi import HTTPException, Response

from nimbusdesk.agent import Agent, ChatResult
from nimbusdesk.dialogs import (
    begin_request, conversation, create_dialog, finish_request, history_context, latest_proposal_id, replay_request,
)
from nimbusdesk.embeddings import EmbeddingUnavailable
from nimbusdesk.memory import MemoryRef
from nimbusdesk.reliability import BudgetExceeded, RequestBudget, RequestCancelled
from nimbusdesk.telemetry import bind_request, set_request_state, stage

log = logging.getLogger(__name__)


def execute_chat(payload, caller, token, key, *, budget, slots, model, embedder, memory_search, configuration, stream=None):
    if key is not None and payload.dialog_id is None:
        raise HTTPException(422, "dialog_id is required with Idempotency-Key")
    if not slots.acquire(blocking=False):
        raise HTTPException(429, "Too many concurrent chat requests", headers={"Retry-After": "1"})
    try:
        dialog_id = payload.dialog_id or create_dialog(caller).dialog_id
        with conversation(caller, dialog_id) as db:
            replay = replay_request(db, dialog_id, payload.message, key)
            version = {"agent_profile": replay["agent_profile"], "config_revision": replay["config_revision"]} if replay else {
                "agent_profile": configuration.profile, "config_revision": configuration.revision,
            }
            request_id = replay["request_id"] if replay else begin_request(db, dialog_id, payload.message, key, **version)
            bind_request(request_id, replayed=bool(replay), **version)
            base = {"dialog_id": dialog_id, "request_id": request_id, "sources": [], "searches": [], "tools": [], **version}
            if stream:
                stream.accept(dialog_id, request_id, replayed=bool(replay), **version)
            if replay:
                result = ChatResult.model_validate(replay["result"]) if replay["result"] else ChatResult(
                    **base, state=replay["state"], answer="Предыдущий запрос был прерван. Для новой попытки используйте новый ключ.",
                )
                if stream and result.state == "completed":
                    stream.publish(result.answer)
                set_request_state(result.state)
                return result

            memory_refs = []
            try:
                budget.remaining()
                with stage("dialog.history") as span:
                    history, inherited_refs = history_context(db, caller, dialog_id)
                    span.set_attribute("history.turns", len(history))
                    span.set_attribute("history.characters", sum(len(turn["user"]) + len(turn["assistant"]) for turn in history))
                memory_unavailable = False
                with stage("memory.search") as span:
                    try:
                        embedder.budget = budget
                        hits = memory_search(caller, payload.message, embedder)
                    except EmbeddingUnavailable:
                        memory_unavailable = True
                        hits = []
                    span.set_attributes({"memory.hits": len(hits), "memory.unavailable": memory_unavailable})
                    for hit in hits:
                        span.add_event("memory.retrieved", {"memory.version": hit.version, "memory.score": hit.score})
                refs = [MemoryRef(memory_id=hit.memory_id, version=hit.version) for hit in hits]
                agent = Agent(caller, token, model, budget=budget, publish=stream.publish if stream else None,
                              rag_query_mode=configuration.rag_query_mode)
                with stage("agent.run", {"context.question_chars": len(payload.message),
                                         "context.history_turns": len(history), "context.memory_items": len(hits)}):
                    result = agent.run(payload.message, history=history, memory=hits,
                                       proposal_id=latest_proposal_id(db, dialog_id)).model_copy(update={
                        "dialog_id": dialog_id, "request_id": request_id,
                        "memory_retrieved": refs, "memory_unavailable": memory_unavailable,
                        **version,
                    })
                context_refs = inherited_refs + [ref.model_dump(mode="json") for ref in refs]
                memory_refs = list({(ref["memory_id"], ref["version"]): ref for ref in context_refs}.values())
                budget.remaining()
                if stream and result.state == "completed":
                    stream.publish_final(result.answer)
                    stream.wait_until_sent()
            except RequestCancelled:
                result = ChatResult(**base, state="cancelled", answer="Запрос отменён.")
            except BudgetExceeded:
                result = ChatResult(**base, state="limit", answer="Достигнут лимит обработки запроса.")
            except Exception:
                with stage("request.persist", {"request.state": "error"}):
                    finish_request(db, request_id, "error")
                raise
            with stage("request.persist", {"request.state": result.state, "assistant.saved": result.state == "completed"}):
                finish_request(db, request_id, result.state, result.answer, memory_refs, result.model_dump(mode="json"))
            set_request_state(result.state)
            return result
    finally:
        slots.release()


def frame(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


class StreamJob:
    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.admission = self.loop.create_future()
        self.queue = asyncio.Queue()
        self.sent = Event()
        self.text = ""
        self.budget = RequestBudget(loop=self.loop, on_retry=lambda info: self.emit("retry", info))

    def emit(self, event: str, data: dict) -> None:
        self.loop.call_soon_threadsafe(self.queue.put_nowait, (event, data))

    def accept(self, dialog_id, request_id, replayed: bool, agent_profile: str | None, config_revision: str | None) -> None:
        def accepted():
            if not self.admission.done():
                self.admission.set_result(None)
        self.loop.call_soon_threadsafe(accepted)
        self.emit("started", {"dialog_id": str(dialog_id), "request_id": str(request_id),
                              "state": "running", "replayed": replayed,
                              "agent_profile": agent_profile, "config_revision": config_revision})

    def publish(self, answer_prefix: str) -> bool:
        self.budget.remaining()
        if not answer_prefix.startswith(self.text):
            if self.text.startswith(answer_prefix):
                return False
            raise RuntimeError("Answer changed after its first text was sent")
        delta = answer_prefix[len(self.text):]
        if delta:
            self.text = answer_prefix
            self.emit("delta", {"text": delta})
        return bool(self.text)

    def wait_until_sent(self) -> None:
        self.emit("_commit", {})
        while not self.sent.wait(min(0.05, self.budget.remaining())):
            pass
        self.budget.remaining()

    def publish_final(self, answer: str) -> None:
        if not answer.startswith(self.text):
            raise RuntimeError("Final answer differs from the text already delivered")
        self.publish(answer)

    def run(self, *args, **kwargs):
        try:
            result = execute_chat(*args, budget=self.budget, stream=self, **kwargs)
            event = "completed" if result.state == "completed" else "cancelled" if result.state == "cancelled" else "error"
            self.emit(event, result.model_dump(mode="json", exclude={"answer"}) | (
                {"detail": result.answer} if event != "completed" else {}
            ))
        except Exception as error:
            def failed(exc=error):
                if not self.admission.done():
                    self.admission.set_exception(exc)
                else:
                    log.error("Streaming request failed", exc_info=(type(exc), exc, exc.__traceback__))
                    self.queue.put_nowait(("error", {"state": "error", "detail": "Сбой обработки потока."}))
            self.loop.call_soon_threadsafe(failed)
        finally:
            self.emit("_end", {})


class SSE(Response):
    media_type = "text/event-stream"

    def __init__(self, job: StreamJob, worker: asyncio.Task):
        super().__init__(headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        del self.headers["content-length"]
        self.job = job
        self.worker = worker

    async def __call__(self, scope, receive, send):
        async def watch_disconnect():
            while (await receive())["type"] != "http.disconnect":
                pass

        async def write():
            await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
            while True:
                try:
                    event, data = await asyncio.wait_for(self.job.queue.get(), timeout=10)
                except TimeoutError:
                    await send({"type": "http.response.body", "body": b": keep-alive\n\n", "more_body": True})
                    continue
                if event == "_end":
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
                    return
                if event == "_commit":
                    self.job.sent.set()
                    continue
                await send({"type": "http.response.body", "body": frame(event, data), "more_body": True})

        with stage("response.sse") as span:
            writer = asyncio.create_task(write())
            watcher = asyncio.create_task(watch_disconnect())
            try:
                done, _ = await asyncio.wait((writer, watcher), return_when=asyncio.FIRST_COMPLETED)
                span.set_attribute("stream.client_disconnected", watcher in done)
                for task in done:
                    task.result()
            except OSError:
                span.set_attribute("stream.client_disconnected", True)
            finally:
                self.job.budget.cancel()
                writer.cancel()
                watcher.cancel()
                await asyncio.gather(writer, watcher, return_exceptions=True)
                await asyncio.shield(self.worker)
