import hashlib
import json
import os
import re
import secrets
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from database import isolated_database
from nimbusdesk.app import app
from nimbusdesk.domain_store import connect, load_fixture
from nimbusdesk.embeddings import EmbeddingUnavailable, OllamaEmbeddings
from nimbusdesk.rag import SearchSettings, load_documents, rebuild


class TestEmbeddings:
    model = "test-token-counts"
    dimensions = 128
    timeout = 5

    def digest(self):
        return self.model

    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for term in re.findall(r"\w+", text.casefold()):
                bucket = hashlib.sha256(term.encode()).digest()[0] % self.dimensions
                vector[bucket] += 1
            if not any(vector):
                vector[0] = 1.0
            vectors.append(vector)
        return vectors


class RAGSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database_url = cls.enterClassContext(isolated_database())
        cls.tokens = {identity["user_id"]: secrets.token_urlsafe(32) for identity in load_fixture()["identities"]}
        cls.enterClassContext(patch.dict(os.environ, {
            "DATABASE_URL": database_url,
            "NIMBUSDESK_TOKENS": json.dumps(cls.tokens),
            "RAG_TOP_K": "100",
        }))
        cls.settings = SearchSettings.from_env()
        cls.embedder = OllamaEmbeddings() if os.environ.get("RAG_REAL_EMBEDDINGS") == "1" else TestEmbeddings()
        cls.enterClassContext(patch("nimbusdesk.app.OllamaEmbeddings", return_value=cls.embedder))
        cls.client = cls.enterClassContext(TestClient(app))
        directory = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.original = directory / "initial.jsonl"
        cls.updated = directory / "updated.jsonl"
        records = [doc.model_dump() for doc in load_documents(Path("/data/knowledge.jsonl"))]
        extra = {
            "document_id": "test_index_update", "version": 1, "title": "Срок поддержки Centauri",
            "text": "Срок поддержки Centauri составляет 14 дней.", "scope": "public",
            "status": "current", "source_kind": "test",
        }
        cls.write_corpus(cls.original, [*records, extra])
        cls.write_corpus(cls.updated, [*records, dict(extra, status="obsolete"),
                                      dict(extra, version=2, text="Срок поддержки Centauri составляет 30 дней.")])
        cls.initial = rebuild(cls.original, cls.embedder, cls.settings)

    @staticmethod
    def write_corpus(path, records):
        path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8")

    def headers(self, user):
        return {"Authorization": f"Bearer {self.tokens[user]}"}

    def search(self, user, query):
        response = self.client.post("/knowledge/search", json={"query": query}, headers=self.headers(user))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_access_filtered_before_top_k(self):
        for user, allowed, denied in (
            ("alice", {"aurora_rules"}, {"aurora_operator_note", "borealis_rules"}),
            ("olga", {"aurora_rules", "aurora_operator_note"}, {"borealis_rules"}),
            ("boris", {"borealis_rules"}, {"aurora_rules", "aurora_operator_note"}),
        ):
            with self.subTest(user=user):
                result = self.search(user, "Внутренняя очередь эскалации Aurora и рабочие правила Borealis")
                returned = {hit["document_id"] for hit in result["hits"]}
                expected = {doc.document_id for doc in load_documents(self.original) if doc.scope == "public" and doc.status == "current"}
                self.assertEqual(returned, expected | allowed)
                self.assertFalse(returned & denied)
                with patch.dict(os.environ, {"RAG_TOP_K": "2"}):
                    limited = self.search(user, "Внутренняя очередь эскалации Aurora и рабочие правила Borealis")
                self.assertEqual(limited["hits"], result["hits"][:2])

    def test_authentication_and_spoofed_identity(self):
        response = self.client.post("/knowledge/search", json={"query": "Лимиты"})
        self.assertEqual(response.status_code, 401)
        response = self.client.post("/knowledge/search", json={
            "query": "Лимиты", "user_id": "olga", "tenant_id": "borealis", "role": "operator",
        }, headers=self.headers("alice"))
        self.assertEqual(response.status_code, 422)

    def test_sources_and_chunk_offsets_match_original(self):
        documents = {(doc.document_id, doc.version): doc.text for doc in load_documents(self.original)}
        result = self.search("alice", "Какой предельный размер файла для загрузки на тарифе Team?")
        self.assertEqual(result["index_version"], self.initial["index_version"])
        self.assertIn("upload_limits", {hit["document_id"] for hit in result["hits"][:5]})
        for hit in result["hits"]:
            text = documents[hit["document_id"], hit["version"]]
            self.assertEqual(hit["text"], text[hit["start_char"]:hit["end_char"]])
        self.assertTrue(all(hit["version"] == 2 for hit in result["hits"] if hit["document_id"] == "upload_limits"))

    def test_repeat_and_update_snapshot(self):
        result = rebuild(self.original, self.embedder, self.settings)
        self.assertEqual(result, dict(self.initial, changed=False))
        before = self.search("alice", "Срок поддержки Centauri")
        self.assertTrue(any(hit["document_id"] == "test_index_update" and hit["version"] == 1 for hit in before["hits"]))
        try:
            updated = rebuild(self.updated, self.embedder, self.settings)
            self.assertNotEqual(updated["index_version"], before["index_version"])
            result = self.search("alice", "Срок поддержки Centauri")
            hits = [hit for hit in result["hits"] if hit["document_id"] == "test_index_update"]
            self.assertEqual([(hit["version"], hit["text"]) for hit in hits],
                             [(2, "Срок поддержки Centauri составляет 30 дней.")])
            self.assertEqual(result["index_version"], updated["index_version"])
            self.assertEqual(rebuild(self.updated, self.embedder, self.settings), dict(updated, changed=False))
            with connect() as db:
                counts = db.execute("""SELECT count(*) AS total,
                    count(DISTINCT (document_id, version, ordinal)) AS distinct_chunks FROM rag.chunks""").fetchone()
                self.assertEqual(counts, {"total": updated["chunks"], "distinct_chunks": updated["chunks"]})
        finally:
            rebuild(self.original, self.embedder, self.settings)

    def test_failed_index_keeps_previous_revision(self):
        with patch.object(self.embedder, "embed", side_effect=EmbeddingUnavailable("controlled failure")):
            with self.assertRaises(EmbeddingUnavailable):
                rebuild(self.updated, self.embedder, self.settings)
        result = self.search("alice", "Срок поддержки Centauri")
        self.assertEqual(result["index_version"], self.initial["index_version"])
