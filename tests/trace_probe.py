"""Verify live and failure traces against the local Jaeger API."""

import json
import os
import secrets
from datetime import datetime, timezone
from time import monotonic, sleep
from unittest.mock import patch

import httpx

from database import isolated_database
from nimbusdesk.domain_store import load_fixture
from test_memory import run_http_process
from test_reliability import Upstream, events, fake_http


def stream(client, token: str, message: str, *, cancel=False):
    headers = {"Authorization": f"Bearer {token}"}
    dialog_id = client.post("/dialogs", headers=headers).raise_for_status().json()["dialog_id"]
    fragments = []
    terminal = None
    retries = []
    with client.stream("POST", "/chat/stream", headers=headers,
                       json={"dialog_id": dialog_id, "message": message}) as response:
        response.raise_for_status()
        trace_id = response.headers["x-trace-id"]
        for event, body in events(response):
            if event == "delta":
                fragments.append(body["text"])
                if cancel:
                    break
            elif event == "retry":
                retries.append(body["status"])
            elif event in {"completed", "error", "cancelled"}:
                terminal = body
    deadline = monotonic() + 5
    while True:
        details = client.get(f"/dialogs/{dialog_id}", headers=headers).raise_for_status().json()
        status = details["requests"][0]["state"]
        if status != "running" or monotonic() > deadline:
            break
        sleep(0.05)
    if cancel:
        assert status == "cancelled", status
        assert [msg["role"] for msg in details["messages"]] == ["user"], details
    else:
        assert status == "completed" and terminal and terminal["state"] == status, terminal
    return {"trace_id": trace_id, "question": message, "text_fragments": len(fragments), "client_retry_statuses": retries,
            "persisted_state": status, "request_id": details["requests"][0]["request_id"]}


def trace_from_jaeger(client, trace_id):
    deadline = monotonic() + 10
    while monotonic() < deadline:
        response = client.get(f"/api/traces/{trace_id}")
        if response.is_success and response.json()["data"]:
            data = response.json()["data"][0]
            if any(span["operationName"] == "POST /chat/stream" for span in data["spans"]):
                return data
        sleep(0.2)
    raise AssertionError(f"Jaeger did not return the completed trace {trace_id}")


def tags(span):
    return {tag["key"]: tag["value"] for tag in span["tags"]}


def analyze(record, trace, expected_names):
    spans = trace["spans"]
    root = next(span for span in spans if span["operationName"] == "POST /chat/stream")
    attrs = tags(root)
    names = {span["operationName"] for span in spans}
    required = {"dialog.history", "memory.search", "agent.run", "request.persist", "response.sse", "llm.chat"} | expected_names
    assert required <= names, (required - names, names)
    assert attrs["request.id"] == record["request_id"], attrs
    assert attrs["request.state"] == record["persisted_state"], attrs
    assert attrs["request.duration_ms"] >= attrs["request.ttft_ms"] > 0, attrs
    calls = [tags(span) for span in spans if span["operationName"] == "llm.chat"]
    assert attrs["llm.attempts"] == len(calls)
    retries = record["client_retry_statuses"]
    assert attrs["upstream.retries"] == len(retries)
    if retries:
        assert {call.get("http.response.status_code") for call in calls} >= set(retries), calls
        assert any(call["llm.attempt"] >= 2 and call["llm.state"] == "completed" for call in calls)
    if record["persisted_state"] == "cancelled":
        assert attrs["request.disconnected"] and attrs["llm.attempts_missing_usage"] > 0, attrs
        assert any(call["llm.state"] == "cancelled" for call in calls), calls
    if "tool.get_service_status" in required:
        domains = {trace["processes"][span["processID"]]["serviceName"] for span in spans}
        assert "nimbusdesk-domain" in domains, domains
    secret_values = json.loads(os.environ["NIMBUSDESK_TOKENS"]).values()
    exported = json.dumps(trace, ensure_ascii=False)
    assert record["question"] not in exported and not any(token in exported for token in secret_values)
    record["measurements"] = {key: value for key, value in attrs.items()
                              if key.startswith(("request.duration", "request.ttft", "llm.", "upstream.retries"))}
    record["model_attempts"] = calls
    record["trace"] = trace


def main():
    records = {}
    token = json.loads(os.environ["NIMBUSDESK_TOKENS"])["alice"]
    with httpx.Client(base_url="http://app:8000", timeout=160, trust_env=False) as client:
        records["ordinary"] = stream(client, token, "Можно загрузить файл 800 МиБ на Team?")
        records["multiple_tools"] = stream(client, token,
            "Какой у моей организации текущий тариф и есть ли сегодня массовая проблема с загрузкой файлов?")
        metrics = client.get("/metrics").raise_for_status().text
        for name in ("nimbusdesk_request_duration_seconds_count", "nimbusdesk_request_ttft_seconds_count",
                     "nimbusdesk_model_tokens_total"):
            assert name in metrics, name
        live_metrics = [line for line in metrics.splitlines() if line.startswith((
            "nimbusdesk_request_ttft_seconds_count", "nimbusdesk_request_duration_seconds_count", "nimbusdesk_model_tokens_total",
        ))]

    fake = Upstream()
    fake.failures = [429, 503]
    tokens = {person["user_id"]: secrets.token_urlsafe(32) for person in load_fixture()["identities"]}
    with isolated_database() as dsn, fake_http(fake.handle) as url, patch.dict(os.environ, {
        "DATABASE_URL": dsn, "OLLAMA_URL": url, "NIMBUSDESK_TOKENS": json.dumps(tokens),
    }):
        with run_http_process() as client:
            records["retry"] = stream(client, tokens["alice"], "Привет, NimbusDesk!")
            fake.watch_stream_close = True
            records["cancel"] = stream(client, tokens["alice"], "Привет, это проверка отмены.", cancel=True)
            assert fake.closed.wait(2), "cancelled Ollama connection did not close"
        with httpx.Client(base_url=os.environ["JAEGER_URL"], timeout=5, trust_env=False) as jaeger:
            for name in ("retry", "cancel"):
                analyze(records[name], trace_from_jaeger(jaeger, records[name]["trace_id"]), set())
                records[name]["provider"] = "controlled_ollama_imitation"

    with httpx.Client(base_url=os.environ["JAEGER_URL"], timeout=5, trust_env=False) as jaeger:
        for name, tool_names in (("ordinary", {"tool.search_knowledge", "knowledge.search"}),
                                 ("multiple_tools", {"tool.get_account", "tool.get_service_status"})):
            analyze(records[name], trace_from_jaeger(jaeger, records[name]["trace_id"]), tool_names)
            records[name]["provider"] = "local_ollama_qwen3:4b"
    print(json.dumps({"recorded_at_utc": datetime.now(timezone.utc).isoformat(), "live_metrics_excerpt": live_metrics,
                      "scenarios": records}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
