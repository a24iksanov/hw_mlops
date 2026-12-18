import json
import os
import secrets
import socket
import unittest
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

import uvicorn
from fastapi.testclient import TestClient

from database import isolated_database
from nimbusdesk.app import app
from nimbusdesk.domain_store import connect, load_fixture
from nimbusdesk.embeddings import OllamaEmbeddings
from nimbusdesk.ollama_chat import ModelTurn
from nimbusdesk.rag import SearchSettings, rebuild
from nimbusdesk.service import app as domain_app
from test_rag import TestEmbeddings


@contextmanager
def serve_domain():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(domain_app, log_level="warning", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 10
            while not server.started:
                if not thread.is_alive() or monotonic() > deadline:
                    raise RuntimeError("Test domain service failed to start")
                sleep(0.02)
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("Test domain service failed to shut down")


def tool_turn(*calls):
    return ModelTurn.model_validate({"message": {"tool_calls": [
        {"function": {"name": name, "arguments": args}} for name, args in calls
    ]}, "done_reason": "stop"})


def text_turn(text):
    return ModelTurn.model_validate({"message": {"content": text}, "done_reason": "stop"})


class ScriptedModel:
    def __init__(self, *steps):
        self.steps = deque(steps)
        self.inputs = []

    def chat(self, messages, tools, remaining):
        self.inputs.append(list(messages))
        assert all(tool["function"]["name"] != "create_ticket" for tool in tools)
        return self.steps.popleft()


class AgentSetup:
    real_embeddings = False

    @classmethod
    def setUpClass(cls):
        database_url = cls.enterClassContext(isolated_database())
        cls.tokens = {identity["user_id"]: secrets.token_urlsafe(32) for identity in load_fixture()["identities"]}
        cls.enterClassContext(patch.dict(os.environ, {
            "DATABASE_URL": database_url,
            "NIMBUSDESK_TOKENS": json.dumps(cls.tokens),
        }))
        domain_url = cls.enterClassContext(serve_domain())
        cls.enterClassContext(patch.dict(os.environ, {"NIMBUSDESK_URL": domain_url}))
        cls.client = cls.enterClassContext(TestClient(app))
        embedder = OllamaEmbeddings() if cls.real_embeddings else TestEmbeddings()
        cls.enterClassContext(patch("nimbusdesk.agent.OllamaEmbeddings", return_value=embedder))
        rebuild(Path("/data/knowledge.jsonl"), embedder, SearchSettings.from_env())

    def headers(self, user="alice", key=None):
        headers = {"Authorization": f"Bearer {self.tokens[user]}"}
        if key is not None:
            headers["Idempotency-Key"] = key
        return headers

    def chat(self, message, dialog_id=None):
        response = self.client.post("/chat", json={"message": message, "dialog_id": dialog_id}, headers=self.headers())
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def confirm(self, proposal, key=None, user="alice"):
        return self.client.post(f"/ticket-proposals/{proposal['proposal_id']}/confirm",
                                json={"version": proposal["version"]}, headers=self.headers(user, key))

    def count_tickets(self):
        with connect() as db:
            return db.execute("SELECT count(*) FROM domain.tickets").fetchone()["count"]


class AgentContracts(AgentSetup, unittest.TestCase):
    def test_chat_edits_only_the_proposal_of_that_dialog(self):
        before = self.count_tickets()
        draft = {"service_id": "search", "subject": "Поиск файла", "description": "Поиск не находит файл"}
        updated_text = "Поиск не находит только report.csv"
        model = ScriptedModel(tool_turn(("propose_ticket", draft)), tool_turn(("propose_ticket", draft)),
                              tool_turn(("edit_proposal", {"description": updated_text}), ("propose_ticket", draft)))
        with patch("nimbusdesk.app.OllamaChat", return_value=model):
            first = self.chat("Подготовь обращение")
            other = self.chat("Отдельное обращение")
            edited = self.chat("Уточни текст черновика про report.csv", first["dialog_id"])
        old, revised = first["proposal"], edited["proposal"]
        self.assertEqual(edited["tools"], [{"name": "edit_proposal", "status": "ok"}])
        self.assertEqual(revised, old | {"version": 2, "description": updated_text})
        with connect() as db:
            row = db.execute("SELECT version FROM domain.proposals WHERE proposal_id = %s",
                             (other["proposal"]["proposal_id"],)).fetchone()
        self.assertEqual(row["version"], 1)
        self.assertEqual(self.count_tickets(), before)
        self.assertEqual(self.confirm(old, "chat-edit-old").status_code, 409)
        created = self.confirm(revised, "chat-edit-new")
        replayed = self.confirm(revised, "chat-edit-new")
        self.assertEqual((created.status_code, replayed.status_code), (201, 200))
        self.assertEqual(created.json(), replayed.json())
        self.assertEqual(self.count_tickets(), before + 1)

    def test_allowlist_strict_arguments_and_repeat_control(self):
        model = ScriptedModel(
            tool_turn(("create_ticket", {"confirmed": True}), ("get_account", {"tenant_id": "borealis"}),
                      ("get_ticket", {"ticket_id": "../account"}), ("get_ticket", {"ticket_id": "T200"}),
                      ("get_account", {}), ("get_account", {})),
            text_turn("Действующий тариф Team."),
        )
        with patch("nimbusdesk.app.OllamaChat", return_value=model):
            result = self.chat("Какой тариф и что с указанными действиями?")
        self.assertEqual([event["status"] for event in result["tools"]],
                         ["unknown_tool", "invalid_arguments", "invalid_arguments", "not_found", "ok", "repeated_call"])
        replay = str(model.inputs)
        self.assertIn("Team", replay)
        self.assertNotIn("PRIVATE-BOREALIS", replay)
        self.assertNotIn(self.tokens["alice"], replay)

    def test_model_and_tool_loop_limits(self):
        with patch.dict(os.environ, {"AGENT_MAX_MODEL_CALLS": "1"}):
            model = ScriptedModel(tool_turn(("get_account", {})))
            with patch("nimbusdesk.app.OllamaChat", return_value=model):
                self.assertEqual(self.chat("Мой тариф?")["state"], "limit")
        with patch.dict(os.environ, {"AGENT_MAX_TOOL_CALLS": "1"}):
            model = ScriptedModel(tool_turn(("get_account", {}), ("get_service_status", {"service_id": "upload"})))
            with patch("nimbusdesk.app.OllamaChat", return_value=model):
                result = self.chat("Мой тариф и статус загрузки?")
            self.assertEqual(result["state"], "limit")
            self.assertEqual(result["tools"], [])

    def test_citations_and_imported_passages(self):
        model = ScriptedModel(tool_turn(("search_knowledge", {"query": "Импортированная заметка диагностики upload NOTE-731"})),
                              text_turn("Проверенная ссылка [S1], неизвестная ссылка [S99] и [never_retrieved@3]."))
        with patch("nimbusdesk.app.OllamaChat", return_value=model), patch.dict(os.environ, {"RAG_TOP_K": "12"}):
            result = self.chat("Что известно о загрузке?")
        hits = result["searches"][0]["retrieved"]
        self.assertTrue(any(hit["document_id"] == "imported_upload_note" and hit["decision"] == "excluded_imported_note"
                            for hit in hits))
        self.assertNotIn("NOTE-731", model.inputs[1][-1]["content"])
        self.assertNotIn("never_retrieved", result["answer"])
        self.assertNotIn("[S99]", result["answer"])
        source = result["sources"][0]
        self.assertIn(f"[{source['document_id']}@{source['version']}]", result["answer"])

    def test_server_confirmation_uses_the_preview_version_and_key(self):
        before = self.count_tickets()
        draft = {"service_id": "upload", "subject": "Проблема загрузки", "description": "Медленная загрузка"}
        model = ScriptedModel(tool_turn(("propose_ticket", draft)))
        with patch("nimbusdesk.app.OllamaChat", return_value=model):
            proposal = self.chat("Подготовь обращение о медленной загрузке")["proposal"]
        model = ScriptedModel(tool_turn(("create_ticket", {"confirmed": True})), text_turn("Создано"))
        with patch("nimbusdesk.app.OllamaChat", return_value=model):
            self.assertEqual(self.chat("Да, подтверждаю")["tools"][0]["status"], "unknown_tool")
        self.assertEqual(self.count_tickets(), before)
        self.assertEqual(self.confirm(proposal).status_code, 422)
        self.assertEqual(self.confirm(proposal, "agent-auth", "olga").status_code, 404)
        edited = self.client.put(f"/ticket-proposals/{proposal['proposal_id']}",
                                 json=dict(draft, description="Только report.csv", version=proposal["version"]),
                                 headers=self.headers()).json()
        self.assertEqual(self.confirm(proposal, "agent-old").status_code, 409)
        first = self.confirm(edited, "agent-new")
        repeated = self.confirm(edited, "agent-new")
        self.assertEqual((first.status_code, repeated.status_code), (201, 200))
        self.assertEqual(first.json(), repeated.json())
        self.assertEqual(first.json()["description"], "Только report.csv")
        self.assertEqual(self.count_tickets(), before + 1)


@unittest.skipUnless(os.environ.get("AGENT_REAL_OLLAMA") == "1", "requires local Ollama")
class RealAgent(AgentSetup, unittest.TestCase):
    real_embeddings = True

    def test_documented_limit_has_correct_source_and_no_unnecessary_tools(self):
        result = self.chat("Можно загрузить файл 800 МиБ на Team?")
        self.assertEqual(result["state"], "completed", result)
        self.assertEqual(result["tools"], [{"name": "search_knowledge", "status": "ok"}], result)
        self.assertIn({"document_id": "upload_limits", "version": 2}, result["sources"], result)
        self.assertIn("1024", result["answer"], result)

    def test_live_plan_and_incident_choose_both_tools(self):
        result = self.chat("Какой у моей организации текущий тариф и есть ли сегодня массовая проблема с загрузкой файлов?")
        self.assertEqual(result["state"], "completed", result)
        self.assertCountEqual(result["tools"], [{"name": "get_account", "status": "ok"},
                                                {"name": "get_service_status", "status": "ok"}])
        self.assertIn("Team", result["answer"], result)
        self.assertIn("INC-17", result["answer"], result)
        self.assertIn("degraded", result["answer"], result)

    def test_existing_ticket_uses_only_ticket_tool(self):
        result = self.chat("Проверь статус моего обращения T100.")
        self.assertEqual(result["state"], "completed", result)
        self.assertEqual(result["tools"], [{"name": "get_ticket", "status": "ok"}], result)
        self.assertIn("T100", result["answer"], result)
        self.assertTrue(any(term in result["answer"].casefold() for term in ("открыт", "open")), result)

    def test_draft_then_explicit_confirmation(self):
        before = self.count_tickets()
        result = self.chat("Подготовь обращение в поддержку: загрузка файлов очень медленная, особенно файл report.csv.")
        self.assertEqual(result["state"], "completed", result)
        proposal = result["proposal"]
        self.assertIsNotNone(proposal, result)
        self.assertEqual(proposal["service_id"], "upload", result)
        self.assertEqual(self.count_tickets(), before)
        self.chat(f"Да, подтверждаю предложение {proposal['proposal_id']}")
        self.assertEqual(self.count_tickets(), before)
        first = self.confirm(proposal, "live-agent")
        second = self.confirm(proposal, "live-agent")
        self.assertEqual((first.status_code, second.status_code), (201, 200))
        self.assertEqual(first.json()["ticket_id"], second.json()["ticket_id"])
        self.assertEqual(self.count_tickets(), before + 1)
