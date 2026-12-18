import json
import os
import secrets
import socket
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from database import isolated_database
from nimbusdesk.app import app
from nimbusdesk.domain_store import connect, load_fixture
from nimbusdesk.ollama_chat import answer_prefix
from test_agent import serve_domain
from test_memory import run_http_process


class Upstream:
    def __init__(self):
        self.failures = []
        self.plans = 0
        self.answers = 0
        self.embeds = 0
        self.embedding_error = False
        self.gate = None
        self.drop_stream = False
        self.stall_plan = 0
        self.watch_stream_close = False
        self.closed = Event()
        self.finished = Event()
        self.plan = dict(status_service=None, account_required=False, knowledge_query=None, ticket_id=None, proposal=None)
        self.reply = 'Первая часть. Вторая «цитата» и знак \\.'

    def handle(self, request, payload):
        if request.path == "/api/tags":
            request.json_reply(200, {"models": [{"name": os.environ["EMBEDDING_MODEL"], "digest": "test-embedding"}]})
            return
        if request.path == "/api/embed":
            self.embeds += 1
            if self.embedding_error:
                request.json_reply(503, {"error": "embedding backend unavailable"})
                return
            raise AssertionError("Unexpected embedding request")
        if not payload.get("stream"):
            self.plans += 1
            if self.stall_plan:
                sleep(self.stall_plan)
            request.json_reply(200, {"done_reason": "stop", "message": {"content": json.dumps(self.plan)},
                                     "prompt_eval_count": 11, "eval_count": 17})
            return
        self.answers += 1
        if self.failures:
            status = self.failures.pop(0)
            request.json_reply(status, {"error": "controlled"}, {"Retry-After": "1" if status == 429 else "0"})
            return

        raw = json.dumps({"answer": self.reply}, ensure_ascii=True)
        request.send_response(200)
        request.send_header("Content-Type", "application/x-ndjson")
        request.send_header("Transfer-Encoding", "chunked")
        request.end_headers()

        def chunk(event):
            data = (json.dumps(event) + "\n").encode()
            request.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            request.wfile.flush()

        try:
            # Cut exactly after the first sentence, within the JSON string.
            stop = raw.index(".") + 1
            chunk({"message": {"content": raw[:stop]}, "done": False})
            if self.drop_stream:
                request.connection.shutdown(socket.SHUT_RDWR)
                return
            if self.watch_stream_close:
                request.connection.settimeout(4)
                if request.connection.recv(1, socket.MSG_PEEK) == b"":
                    self.closed.set()
                return
            if self.gate is not None and not self.gate.wait(5):
                return
            for offset in range(stop, len(raw), 5):
                chunk({"message": {"content": raw[offset:offset + 5]}, "done": False})
            chunk({"message": {"content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 19, "eval_count": 23})
            request.wfile.write(b"0\r\n\r\n")
            self.finished.set()
        except (BrokenPipeError, ConnectionResetError):
            self.closed.set()


@contextmanager
def fake_http(callback):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def json_reply(self, status, payload, headers=None):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            try:
                callback(self, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True

        def do_GET(self):
            callback(self, None)

        do_PUT = do_POST

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield "http://%s:%s" % server.server_address
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def events(response):
    name = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            name = line[7:]
        if name and line.startswith("data: "):
            yield name, json.loads(line[6:])
            name = None


class StreamingReliability(unittest.TestCase):
    def setUp(self):
        dsn = self.enterContext(isolated_database())
        tokens = {person["user_id"]: secrets.token_urlsafe(32) for person in load_fixture()["identities"]}
        self.headers = {"Authorization": f"Bearer {tokens['alice']}"}
        self.fake = Upstream()
        url = self.enterContext(fake_http(self.fake.handle))
        self.enterContext(patch.dict(os.environ, {"DATABASE_URL": dsn, "NIMBUSDESK_TOKENS": json.dumps(tokens),
                                                 "OLLAMA_URL": url, "AGENT_DEADLINE_SECONDS": "12"}))

    def dialog(self, client):
        return client.post("/dialogs", headers=self.headers).raise_for_status().json()["dialog_id"]

    def stream(self, client, dialog, key, message="Привет"):
        return client.stream("POST", "/chat/stream", headers=self.headers | {"Idempotency-Key": key},
                             json={"dialog_id": dialog, "message": message})

    def history(self, client, dialog):
        return client.get(f"/dialogs/{dialog}", headers=self.headers).raise_for_status().json()

    def test_sse_retries_429_and_503_replays_success_and_rejects_mismatched_key(self):
        self.fake.failures = [429, 503]
        self.fake.gate = Event()
        with run_http_process() as client:
            dialog = self.dialog(client)
            with self.stream(client, dialog, "stream-replay") as response:
                self.assertIn("text/event-stream", response.headers["Content-Type"])
                stream = events(response.raise_for_status())
                first = []
                for event, data in stream:
                    first.append((event, data))
                    if event == "delta":
                        break
                self.assertEqual([event for event, _ in first], ["started", "retry", "retry", "delta"])
                self.assertEqual([data["status"] for event, data in first if event == "retry"], [429, 503])
                self.assertEqual(first[1][1]["delay_seconds"], 1)
                self.assertFalse(self.fake.finished.is_set())
                self.fake.gate.set()
                emitted = first + list(stream)
            self.assertEqual(emitted[-1][0], "completed")
            self.assertEqual("".join(data["text"] for event, data in emitted if event == "delta"), self.fake.reply)
            request_id = emitted[-1][1]["request_id"]
            # The same key works across JSON and SSE, without another generation.
            replay = client.post("/chat", headers=self.headers | {"Idempotency-Key": "stream-replay"},
                                 json={"dialog_id": dialog, "message": "Привет"}).raise_for_status().json()
            self.assertEqual((replay["request_id"], replay["answer"]), (request_id, self.fake.reply))
            self.assertEqual((self.fake.plans, self.fake.answers), (1, 3))
            conflict = client.post("/chat/stream", headers=self.headers | {"Idempotency-Key": "stream-replay"},
                                   json={"dialog_id": dialog, "message": "Другой текст"})
            self.assertEqual(conflict.status_code, 409)
            self.assertEqual(len(self.history(client, dialog)["requests"]), 1)

    def test_disconnect_cancels_upstream_and_partial_answer_is_never_replayed(self):
        self.fake.watch_stream_close = True
        with run_http_process() as client:
            dialog = self.dialog(client)
            with self.stream(client, dialog, "disconnect") as response:
                stream = events(response.raise_for_status())
                self.assertEqual(next(stream)[0], "started")
                self.assertEqual(next(stream), ("delta", {"text": "Первая часть."}))
            self.assertTrue(self.fake.closed.wait(4), "upstream TCP connection was not closed on cancellation")
            deadline = monotonic() + 4
            while True:
                history = self.history(client, dialog)
                if history["requests"][0]["state"] == "cancelled" or monotonic() >= deadline:
                    break
                sleep(0.02)
            self.assertEqual(history["requests"][0]["state"], "cancelled")
            self.assertEqual([msg["role"] for msg in history["messages"]], ["user"])
            with self.stream(client, dialog, "disconnect") as response:
                self.assertEqual([event for event, _ in events(response.raise_for_status())], ["started", "cancelled"])
            self.assertEqual(self.fake.answers, 1)
            self.fake.watch_stream_close = False
            self.fake.reply = "Новый цельный ответ."
            with self.stream(client, dialog, "new-attempt") as response:
                emitted = list(events(response.raise_for_status()))
            self.assertEqual("".join(data["text"] for event, data in emitted if event == "delta"), "Новый цельный ответ.")

    def test_upstream_loss_after_text_is_terminal(self):
        self.fake.drop_stream = True
        with run_http_process() as client:
            dialog = self.dialog(client)
            with self.stream(client, dialog, "upstream-drop") as response:
                self.assertEqual([event for event, _ in events(response.raise_for_status())], ["started", "delta", "error"])
            self.assertEqual(self.fake.answers, 1)
            history = self.history(client, dialog)
            self.assertEqual(history["requests"][0]["state"], "error")
            self.assertEqual([msg["role"] for msg in history["messages"]], ["user"])

    def test_embedding_failure_is_bounded_and_reported_as_tool_error(self):
        self.fake.embedding_error = True
        self.fake.plan["knowledge_query"] = "Лимиты загрузки"
        with run_http_process() as client:
            dialog = self.dialog(client)
            with self.stream(client, dialog, "embedding-failure") as response:
                emitted = list(events(response.raise_for_status()))
            self.assertEqual(len([event for event, _ in emitted if event == "retry"]), 2)
            terminal = emitted[-1][1]
            self.assertEqual(terminal["tools"], [{"name": "search_knowledge", "status": "search_unavailable"}])
            self.assertEqual(terminal["sources"], [])
            self.assertEqual(self.fake.embeds, 3)
            self.assertIn("Не удалось подтвердить", self.history(client, dialog)["messages"][-1]["content"])

    def test_deadline_and_capacity_limit(self):
        self.fake.stall_plan = 1.5
        with patch.dict(os.environ, {"AGENT_DEADLINE_SECONDS": "0.7", "OLLAMA_TIMEOUT_SECONDS": "0.15"}):
            with run_http_process() as client:
                dialog = self.dialog(client)
                started = monotonic()
                with self.stream(client, dialog, "slow") as response:
                    emitted = list(events(response.raise_for_status()))
                self.assertLess(monotonic() - started, 1.5)
                self.assertEqual(emitted[-1][0], "error")
                self.assertFalse(any(event == "delta" for event, _ in emitted))
                self.assertLessEqual(self.fake.plans, 3)
                self.assertEqual([msg["role"] for msg in self.history(client, dialog)["messages"]], ["user"])
        self.fake.stall_plan = 0
        self.fake.gate = Event()
        with patch.dict(os.environ, {"CHAT_MAX_PARALLEL": "1"}):
            with run_http_process() as client:
                first, second = self.dialog(client), self.dialog(client)
                with self.stream(client, first, "busy") as response:
                    stream = events(response.raise_for_status())
                    self.assertEqual(next(stream)[0], "started")
                    self.assertEqual(next(stream)[0], "delta")
                    with self.stream(client, second, "capacity") as overflow:
                        self.assertEqual((overflow.status_code, overflow.headers["Retry-After"]), (429, "1"))
                    self.fake.gate.set()
                    self.assertEqual(list(stream)[-1][0], "completed")

    def test_json_string_prefix_handles_split_escape_and_surrogates(self):
        self.assertEqual(answer_prefix(r'{"answer":"one\n\uD83D'), "one\n")
        self.assertEqual(answer_prefix(r'{"answer":"one\n\uD83D\uDE80\""}'), 'one\n🚀"')

    def test_confirm_retries_lost_http_response_with_same_key(self):
        with serve_domain() as domain:
            draft = {"service_id": "upload", "subject": "Файл", "description": "Медленная загрузка"}
            proposal = httpx.post(f"{domain}/ticket-proposals", headers=self.headers, json=draft).raise_for_status().json()
            returned = []

            def proxy(request, payload):
                response = httpx.post(f"{domain}{request.path}", json=payload, headers={
                    "Authorization": request.headers["Authorization"], "Idempotency-Key": request.headers["Idempotency-Key"],
                }).raise_for_status()
                returned.append((response.status_code, response.json()["ticket_id"]))
                if len(returned) == 1:
                    request.connection.shutdown(socket.SHUT_RDWR)
                else:
                    request.json_reply(response.status_code, response.json())

            with fake_http(proxy) as proxy_url, patch.dict(os.environ, {"NIMBUSDESK_URL": proxy_url}):
                with TestClient(app) as client:
                    response = client.post(f"/ticket-proposals/{proposal['proposal_id']}/confirm", json={"version": 1},
                                           headers=self.headers | {"Idempotency-Key": "lost-commit"})
            self.assertEqual([status for status, _ in returned], [201, 200])
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual({ticket_id for _, ticket_id in returned}, {response.json()["ticket_id"]})
            with connect() as db:
                actual = db.execute("SELECT count(*) FROM domain.tickets WHERE proposal_id = %s",
                                    (proposal["proposal_id"],)).fetchone()["count"]
            self.assertEqual(actual, 1)
