"""Exercise profile switches with real Ollama and one persistent, isolated database."""

import argparse
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx

from database import isolated_database
from nimbusdesk.configuration import fingerprint
from nimbusdesk.domain_store import connect, load_fixture
from nimbusdesk.embeddings import OllamaEmbeddings
from nimbusdesk.rag import SearchSettings, initialize, rebuild
from test_agent import serve_domain
from test_memory import run_http_process
from test_reliability import events
from trace_probe import tags, trace_from_jaeger

PROFILE_FILES = Path("/app/config")
TICKET_QUESTION = "Проверь статус моего обращения T100."


def get_configuration(client, headers):
    return client.get("/configuration", headers=headers).raise_for_status().json()


def verify_rag(client, headers, config):
    with client.stream("POST", "/chat/stream", headers=headers,
                       json={"message": "Можно загрузить файл 800 МиБ на Team?"}) as response:
        response.raise_for_status()
        trace_id = response.headers["X-Trace-Id"]
        frames = list(events(response))
    end, data = frames[-1]
    assert end == "completed" and data["config_revision"] == config["revision"], frames
    assert {source["document_id"] for source in data["sources"]} >= {"upload_limits"}, data
    return trace_id


def switch():
    tokens = {person["user_id"]: secrets.token_urlsafe(32) for person in load_fixture()["identities"]}
    headers = {"Authorization": f"Bearer {tokens['alice']}"}
    phases = []
    dialog_id = prior = original = None
    with isolated_database() as dsn, patch.dict(os.environ, {
        "NIMBUSDESK_TOKENS": json.dumps(tokens), "DATABASE_URL": dsn,
    }), serve_domain() as domain, patch.dict(os.environ, {"NIMBUSDESK_URL": domain}):
        initialize()
        index = rebuild(Path("/data/knowledge.jsonl"), OllamaEmbeddings(), SearchSettings.from_env())
        for number, name in enumerate(("baseline", "candidate", "baseline"), 1):
            settings = json.loads((PROFILE_FILES / f"{name}.json").read_text())
            with patch.dict(os.environ, settings | {"NIMBUSDESK_PROFILE": name}), run_http_process() as client:
                config = get_configuration(client, headers)
                assert config["profile"] == name and config["rag_query_mode"] == settings["RAG_QUERY_MODE"], config
                if dialog_id is None:
                    dialog_id = client.post("/dialogs", headers=headers).raise_for_status().json()["dialog_id"]
                url = f"/dialogs/{dialog_id}"
                before = client.get(url, headers=headers).raise_for_status().json()
                assert prior is None or before == prior, (number, before)
                replay = None
                body = {"dialog_id": dialog_id, "message": TICKET_QUESTION}
                if number == 2:
                    replay = client.post("/chat", json=body, headers=headers | {
                        "Idempotency-Key": "release-switch-1",
                    }).raise_for_status().json()
                    assert replay == original and replay["agent_profile"] == "baseline", replay
                    assert client.get(url, headers=headers).raise_for_status().json() == before
                current = client.post("/chat", json=body, headers=headers | {
                    "Idempotency-Key": f"release-switch-{number}",
                }).raise_for_status().json()
                assert current["state"] == "completed" and current["answer"], current
                assert (current["agent_profile"], current["config_revision"]) == (name, config["revision"]), current
                if number == 1:
                    original = current
                prior = client.get(url, headers=headers).raise_for_status().json()
                assert prior["messages"][:len(before["messages"])] == before["messages"]
                assert prior["requests"][:-1] == before["requests"]
                assert len(prior["messages"]) == 2 * number and len(prior["requests"]) == number
                assert prior["requests"][-1]["request_id"] == current["request_id"]
                assert prior["requests"][-1]["config_revision"] == config["revision"]
                rag_trace = verify_rag(client, headers, config)
                phases.append({"configuration": config, "dialog_id": dialog_id, "message_count_before": len(before["messages"]),
                               "message_count_after": len(prior["messages"]), "requests": prior["requests"],
                               "history_before_sha256": fingerprint(before["messages"]),
                               "history_after_sha256": fingerprint(prior["messages"]), "rag_trace_id": rag_trace,
                               "replayed_baseline_request": replay["request_id"] if replay else None})
    assert phases[0]["configuration"]["revision"] == phases[2]["configuration"]["revision"]
    assert phases[0]["configuration"]["revision"] != phases[1]["configuration"]["revision"]
    with httpx.Client(base_url=os.environ["JAEGER_URL"], timeout=5, trust_env=False) as jaeger:
        for phase in phases:
            trace = trace_from_jaeger(jaeger, phase["rag_trace_id"])
            root = tags(next(span for span in trace["spans"] if span["operationName"] == "POST /chat/stream"))
            query = tags(next(span for span in trace["spans"] if span["operationName"] == "knowledge.search"))
            assert root["request.config_revision"] == phase["configuration"]["revision"]
            assert query["rag.query_mode"] == phase["configuration"]["rag_query_mode"]
            assert query["rag.index_version"] == index["index_version"]
            phase["verified_query_mode"] = query["rag.query_mode"]
    return {"at_utc": datetime.now(timezone.utc).isoformat(), "model": os.environ["OLLAMA_MODEL"],
            "index_version": index["index_version"], "phases": phases}


def snapshot():
    """Record the deployed profile and a digest over existing history without writing test messages."""
    tokens = json.loads(os.environ["NIMBUSDESK_TOKENS"])
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=5, trust_env=False) as client:
        config = get_configuration(client, {"Authorization": f"Bearer {tokens['alice']}"})
    with connect() as db:
        result = db.execute(
            """SELECT (SELECT count(*) FROM assistant.dialogs) AS dialogs, count(*) AS requests,
                      md5(coalesce(string_agg(to_jsonb(r)::text, '' ORDER BY r.dialog_id, r.sequence), '')) AS history_md5
               FROM assistant.requests AS r"""
        ).fetchone()
    return {"configuration": config, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    print(json.dumps(snapshot() if args.snapshot else switch(), ensure_ascii=False, indent=2))
