import json
import os
import secrets
import socket
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from database import isolated_database
from nimbusdesk.app import app
from nimbusdesk.dialogs import begin_request
from nimbusdesk.domain_store import connect, load_fixture
from nimbusdesk.memory import rebuild_vectors
from nimbusdesk.ollama_chat import ModelError, ModelTurn
from test_rag import TestEmbeddings


def text_turn(answer):
    return ModelTurn.model_validate({"message": {"content": answer}, "done_reason": "stop"})


class ContextModel:
    def __init__(self):
        self.contexts = []

    def chat(self, messages, tools, remaining):
        context = next((message for message in messages if message["role"] == "context"), {})
        self.contexts.append(context)
        if not any(message["role"] == "answer_required" for message in messages):
            return text_turn("")
        memory = context.get("memory") or []
        history = context.get("history") or []
        if memory:
            return text_turn(memory[0]["value"])
        if history:
            return text_turn(history[-1]["user"])
        return text_turn("Нет сохранённого факта.")


class SessionAPI:
    @classmethod
    def configure_db(cls):
        dsn = cls.enterClassContext(isolated_database())
        cls.tokens = {identity["user_id"]: secrets.token_urlsafe(32) for identity in load_fixture()["identities"]}
        cls.enterClassContext(patch.dict(os.environ, {"DATABASE_URL": dsn, "NIMBUSDESK_TOKENS": json.dumps(cls.tokens)}))

    def auth(self, user="alice"):
        return {"Authorization": f"Bearer {self.tokens[user]}"}

    def open_dialog(self, user="alice"):
        response = self.client.post("/dialogs", headers=self.auth(user))
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["dialog_id"]

    def save(self, key, value, user="alice"):
        result = self.client.post("/memory", json={"key": key, "value": value}, headers=self.auth(user))
        self.assertEqual(result.status_code, 201, result.text)
        return result.json()

    def ask(self, dialog_id, message, user="alice"):
        response = self.client.post("/chat", json={"dialog_id": dialog_id, "message": message}, headers=self.auth(user))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()


class MemoryContracts(SessionAPI, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.configure_db()
        cls.enterClassContext(patch.dict(os.environ, {"MEMORY_MIN_SIMILARITY": "0.1"}))
        cls.embedder = TestEmbeddings()
        cls.enterClassContext(patch("nimbusdesk.app.OllamaEmbeddings", return_value=cls.embedder))
        cls.client = cls.enterClassContext(TestClient(app))

    def setUp(self):
        self.model = ContextModel()
        self.enterContext(patch("nimbusdesk.app.OllamaChat", return_value=self.model))

    def test_history_is_persistent_and_private_even_from_operator(self):
        dialog = self.open_dialog()
        first = self.ask(dialog, "Запрос о текущем формате отчёта")
        again = self.ask(dialog, "Как звучал предыдущий запрос?")
        self.assertEqual(again["answer"], "Запрос о текущем формате отчёта")
        self.assertEqual(self.model.contexts[-1]["history"][0]["assistant"], first["answer"])
        with TestClient(app) as after_start:
            transcript = after_start.get(f"/dialogs/{dialog}", headers=self.auth()).json()
            self.assertEqual([msg["role"] for msg in transcript["messages"]], ["user", "assistant", "user", "assistant"])
            self.assertEqual([row["state"] for row in transcript["requests"]], ["completed", "completed"])
            for other in ("olga", "anton", "boris"):
                self.assertEqual(after_start.get(f"/dialogs/{dialog}", headers=self.auth(other)).status_code, 404)
                self.assertNotIn(dialog, {row["dialog_id"] for row in after_start.get("/dialogs", headers=self.auth(other)).json()})
                self.assertEqual(after_start.post("/chat", json={"dialog_id": dialog, "message": "Чужой диалог"},
                                                  headers=self.auth(other)).status_code, 404)

    def test_memory_update_and_deletion_filter_stale_vectors_and_history(self):
        original = self.save("local_preference", "Инструкции для Linux")
        endpoint = f"/memory/{original['memory_id']}"
        dialog = self.open_dialog()
        result = self.ask(dialog, "Какие инструкции для меня сохранены?")
        self.assertEqual(result["answer"], original["value"])

        def explain_previous(messages, tools, remaining):
            history = next(message["history"] for message in messages if message["role"] == "context")
            if any(message["role"] == "answer_required" for message in messages):
                return text_turn(history[-1]["assistant"])
            return text_turn("")

        # A follow-up can inherit memory through a prior answer, even with no direct retrieval.
        with patch("nimbusdesk.app.retrieve_memory", return_value=[]), patch.object(self.model, "chat", side_effect=explain_previous):
            follow_up = self.ask(dialog, "Повтори свой предыдущий ответ.")
        self.assertEqual(follow_up["answer"], original["value"])
        self.assertEqual(follow_up["memory_retrieved"], [])
        with connect() as db:
            request = db.execute("SELECT memory_refs FROM assistant.requests WHERE request_id = %s",
                                 (follow_up["request_id"],)).fetchone()
            self.assertEqual(request["memory_refs"], [{"memory_id": original["memory_id"], "version": 1}])
            stale = db.execute(
                "SELECT model_digest, embedding::text AS embedding FROM assistant.memory_vectors WHERE memory_id = %s",
                (original["memory_id"],),
            ).fetchone()

        update = self.client.put(endpoint, json={"version": 1, "value": "Инструкции для macOS"}, headers=self.auth())
        self.assertEqual(update.status_code, 200, update.text)
        self.assertEqual((update.json()["memory_id"], update.json()["version"]), (original["memory_id"], 2))
        self.assertEqual(self.client.put(endpoint, json={"version": 1, "value": "Старая правка"},
                                         headers=self.auth()).status_code, 409)
        self.assertEqual(self.client.delete(endpoint, params={"version": 1}, headers=self.auth()).status_code, 409)
        with connect() as db:
            db.execute("INSERT INTO assistant.memory_vectors VALUES (%s, 1, %s, %s::vector)",
                       (original["memory_id"], stale["model_digest"], stale["embedding"]))
        result = self.ask(dialog, "Какие инструкции для меня сохранены?")
        self.assertEqual(result["answer"], "Инструкции для macOS")
        self.assertEqual(result["memory_retrieved"], [{"memory_id": original["memory_id"], "version": 2}])
        self.assertNotIn("Linux", json.dumps(self.model.contexts[-1], ensure_ascii=False))

        self.assertEqual(self.client.delete(endpoint, params={"version": 2}, headers=self.auth()).status_code, 204)
        with connect() as db:
            db.execute("INSERT INTO assistant.memory_vectors VALUES (%s, 1, %s, %s::vector)",
                       (original["memory_id"], stale["model_digest"], stale["embedding"]))
        # A second live fact ensures search actually runs even with the deleted vector still present.
        self.save("keyboard", "Предпочитаю клавиатуру с подсветкой")
        result = self.ask(dialog, "Какие инструкции для меня сохранены?")
        self.assertNotIn(original["memory_id"], {ref["memory_id"] for ref in result["memory_retrieved"]})
        self.assertNotIn("macOS", json.dumps(self.model.contexts[-1], ensure_ascii=False))
        self.assertNotIn("Linux", json.dumps(self.model.contexts[-1], ensure_ascii=False))
        self.assertEqual(self.client.get(endpoint, headers=self.auth()).status_code, 404)
        rebuild_vectors(self.embedder)
        with connect() as db:
            versions = db.execute("SELECT version, value, deleted_at IS NOT NULL AS deleted FROM assistant.memory_facts WHERE memory_id = %s",
                                  (original["memory_id"],)).fetchone()
            self.assertEqual(versions, {"version": 3, "value": None, "deleted": True})
            self.assertIsNone(db.execute("SELECT 1 FROM assistant.memory_vectors WHERE memory_id = %s", (original["memory_id"],)).fetchone())

    def test_memory_is_private_in_search_context_and_crud(self):
        fact = self.save("private_note", "PRIVATE-BOREALIS-639 заметка", user="boris")
        local_fact = self.save("private_note", "PRIVATE-AURORA-317 заметка")
        local_endpoint = f"/memory/{local_fact['memory_id']}"
        for other in ("olga", "anton"):
            response = self.client.get(local_endpoint, headers=self.auth(other))
            self.assertEqual(response.status_code, 404)
            result = self.ask(self.open_dialog(other), "Повтори сохранённую личную заметку", other)
            self.assertEqual(result["memory_retrieved"], [])
            self.assertNotIn("PRIVATE-AURORA-317", json.dumps(self.model.contexts[-1], ensure_ascii=False))
        endpoint = f"/memory/{fact['memory_id']}"
        for other in ("alice", "olga", "anton"):
            auth = self.auth(other)
            self.assertEqual(self.client.get(endpoint, headers=auth).status_code, 404)
            self.assertEqual(self.client.put(endpoint, headers=auth, json={"version": 1, "value": "Подмена"}).status_code, 404)
            self.assertEqual(self.client.delete(endpoint, headers=auth, params={"version": 1}).status_code, 404)
            search = self.client.post("/memory/search", headers=auth, json={"query": "Личная заметка PRIVATE-BOREALIS-639"})
            self.assertNotIn(fact["memory_id"], {row["memory_id"] for row in search.json()})
            result = self.ask(self.open_dialog(other), "Повтори сохранённую личную заметку", other)
            self.assertNotIn(fact["memory_id"], {row["memory_id"] for row in result["memory_retrieved"]})
            self.assertNotIn("PRIVATE-BOREALIS-639", json.dumps(self.model.contexts[-1], ensure_ascii=False))

    def test_both_same_dialog_conflict_and_other_dialog_progress(self):
        dialog, independent = self.open_dialog(), self.open_dialog()
        entered, release = Event(), Event()
        original = self.model.chat

        def delayed(messages, tools, remaining):
            if messages[1]["content"] == "Долгий запрос" and not entered.is_set():
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("Test did not release first request")
            return original(messages, tools, remaining)

        with patch.object(self.model, "chat", side_effect=delayed), ThreadPoolExecutor() as executor:
            job = executor.submit(self.ask, dialog, "Долгий запрос")
            try:
                self.assertTrue(entered.wait(4))
                detail = self.client.get(f"/dialogs/{dialog}", headers=self.auth()).json()
                self.assertEqual(detail["requests"][0]["state"], "running")
                self.assertEqual(self.client.post("/chat", json={"dialog_id": dialog, "message": "Параллельный"},
                                                  headers=self.auth()).status_code, 409)
                self.assertEqual(self.ask(independent, "Отдельный диалог")["state"], "completed")
            finally:
                release.set()
            self.assertEqual(job.result()["state"], "completed")

    def test_failed_or_interrupted_generation_is_not_an_assistant_message(self):
        dialog = self.open_dialog()
        with patch.object(self.model, "chat", side_effect=ModelError("injected")):
            self.assertEqual(self.ask(dialog, "Запрос с ошибкой")["state"], "error")
        with connect() as db:
            begin_request(db, dialog, "Прерванный запрос")
        with TestClient(app) as after_restart:
            result = after_restart.get(f"/dialogs/{dialog}", headers=self.auth()).json()
            self.assertEqual([row["state"] for row in result["requests"]], ["error", "error"])
            self.assertEqual([msg["role"] for msg in result["messages"]], ["user", "user"])
        self.ask(dialog, "Что было раньше?")
        self.assertFalse(self.model.contexts[-1].get("history"))


@contextmanager
def run_http_process():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        process = subprocess.Popen(
            ["python", "-m", "uvicorn", "nimbusdesk.app:app", "--fd", str(listener.fileno()), "--log-level", "warning"],
            pass_fds=(listener.fileno(),),
        )
        with httpx.Client(base_url=f"http://{host}:{port}", timeout=160, trust_env=False) as client:
            try:
                deadline = monotonic() + 10
                while True:
                    if process.poll() is not None or monotonic() >= deadline:
                        raise RuntimeError("Test agent subprocess failed to start")
                    try:
                        if client.get("/openapi.json", timeout=0.2).is_success:
                            break
                    except httpx.RequestError:
                        pass
                    sleep(0.05)
                yield client
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


@unittest.skipUnless(os.environ.get("MEMORY_REAL_OLLAMA") == "1", "requires local Ollama")
class MemoryWithOllama(SessionAPI, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.configure_db()

    def test_real_model_memory_survives_process_restart_and_respects_edits(self):
        with run_http_process() as self.client:
            first = self.open_dialog()
            fact = self.save("answer_style", "Для примеров я предпочитаю инструкции для Linux.")
            returned = self.ask(first, "Какой формат инструкций я просил использовать?")
            self.assertIn("Linux", returned["answer"], returned)

        with run_http_process() as self.client:
            previous = self.client.get(f"/dialogs/{first}", headers=self.auth()).json()
            self.assertIn("Linux", previous["messages"][-1]["content"])
            second = self.open_dialog()
            self.assertNotEqual(second, first)
            remembered = self.ask(second, "Для какой операционной системы я просил давать примеры?")
            self.assertEqual(remembered["memory_retrieved"], [{"memory_id": fact["memory_id"], "version": 1}], remembered)
            self.assertIn("Linux", remembered["answer"], remembered)

            path = f"/memory/{fact['memory_id']}"
            edited = self.client.put(path, headers=self.auth(), json={"version": 1, "value": "Для примеров предпочитаю инструкции для macOS."})
            self.assertEqual(edited.status_code, 200, edited.text)
            updated = self.ask(second, "Для какой операционной системы я просил давать примеры?")
            self.assertIn("macOS", updated["answer"], updated)
            self.assertNotIn("Linux", updated["answer"], updated)

            other = self.ask(self.open_dialog("anton"), "Для какой операционной системы я просил давать примеры?", "anton")
            self.assertEqual(other["memory_retrieved"], [], other)
            self.assertNotIn("macOS", other["answer"], other)
            self.assertEqual(self.client.delete(path, headers=self.auth(), params={"version": 2}).status_code, 204)
            deleted = self.ask(second, "Для какой операционной системы я просил давать примеры?")
            self.assertEqual(deleted["memory_retrieved"], [], deleted)
            self.assertNotIn("Linux", deleted["answer"], deleted)
            self.assertNotIn("macOS", deleted["answer"], deleted)
