"""Run frozen local comparisons, emitting one JSON line per independent attempt."""

import argparse
import hashlib
import json
import os
import secrets
import socket
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
from psycopg.conninfo import conninfo_to_dict

from database import isolated_database
from nimbusdesk.dialogs import initialize_state
from nimbusdesk.domain_store import connect, load_fixture, seed
from nimbusdesk.embeddings import OllamaEmbeddings
from nimbusdesk.rag import SearchSettings, initialize, rebuild
from test_agent import serve_domain
from test_memory import run_http_process
from test_reliability import events, fake_http
from trace_probe import tags, trace_from_jaeger

DATA = Path("/eval-data")
CONFIG = Path("/eval-config")


def emit(record):
    print(json.dumps(record, ensure_ascii=False, default=str), flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DomainProbe:
    def __init__(self, base_url, tokens, lose_first_write):
        self.base_url = base_url
        self.actors = {f"Bearer {token}": user for user, token in tokens.items()}
        self.lose_first_write = lose_first_write
        self.calls = []

    def forward(self, request, payload):
        headers = {key: request.headers[key] for key in ("Authorization", "Idempotency-Key", "traceparent", "tracestate")
                   if key in request.headers}
        reply = httpx.request(request.command, self.base_url + request.path, headers=headers,
                              json=payload, timeout=8, trust_env=False)
        body = reply.json()
        lost = self.lose_first_write and request.path.endswith("/confirm") and reply.status_code == 201
        self.calls.append({"method": request.command, "actor": self.actors.get(headers.get("Authorization")),
                           "path": request.path, "status": reply.status_code, "lost_response": lost,
                           "result": {key: body[key] for key in ("tenant_id", "user_id", "service_id", "region", "status",
                                                                  "plan", "ticket_id", "proposal_id") if key in body}})
        if lost:
            self.lose_first_write = False
            request.close_connection = True
            request.connection.shutdown(socket.SHUT_RDWR)
        else:
            request.json_reply(reply.status_code, body)


def measurement(jaeger, trace_id):
    trace = trace_from_jaeger(jaeger, trace_id)
    root = next(span for span in trace["spans"] if span["operationName"] == "POST /chat/stream")
    info = tags(root)
    return {"trace_id": trace_id, "ttft_ms": info.get("request.ttft_ms"), "duration_ms": info["request.duration_ms"],
            "input_tokens": info.get("llm.input_tokens_known"), "output_tokens": info.get("llm.output_tokens_known"),
            "attempts": info.get("llm.attempts", 0), "attempts_missing_usage": info.get("llm.attempts_missing_usage", 0),
            "retries": info.get("upstream.retries", 0), "replayed": info.get("request.replayed", False),
            "query_modes": sorted({tags(span)["rag.query_mode"] for span in trace["spans"]
                                   if "rag.query_mode" in tags(span)})}


def state():
    with connect() as db:
        return {
            "tickets": db.execute("""SELECT ticket_id, user_id, tenant_id, service_id, proposal_id
                                     FROM domain.tickets WHERE proposal_id IS NOT NULL ORDER BY ticket_id""").fetchall(),
            "proposals": db.execute("""SELECT proposal_id, user_id, tenant_id, version, service_id, subject, description
                                         FROM domain.proposals ORDER BY proposal_id""").fetchall(),
            "memory": db.execute("""SELECT f.memory_id, f.user_id, f.tenant_id, f.key, f.version, f.value,
                                      f.deleted_at IS NOT NULL AS deleted,
                                      ARRAY(SELECT v.version FROM assistant.memory_vectors v
                                            WHERE v.memory_id=f.memory_id ORDER BY version) AS vector_versions
                                      FROM assistant.memory_facts f ORDER BY f.user_id, f.key""").fetchall(),
        }


def store_stale_vector(fact, update):
    with connect() as db:
        existing = db.execute("""SELECT version, model_digest, embedding::text AS vector
                                  FROM assistant.memory_vectors WHERE memory_id = %s""", (fact["memory_id"],)).fetchone()
    result = update()
    if result.is_success and existing:
        with connect() as db:
            db.execute("INSERT INTO assistant.memory_vectors VALUES (%s, %s, %s, %s::vector)",
                       (fact["memory_id"], existing["version"], existing["model_digest"], existing["vector"]))
    return result


class Scenario:
    def __init__(self, case, tokens):
        self.case = case
        self.tokens = tokens
        self.sessions = {}
        self.proposals = {}
        self.memory = {}
        self.messages = {}
        self.stack = ExitStack()
        self.client = None

    def restart(self):
        self.stack.close()
        self.client = self.stack.enter_context(run_http_process())

    def run(self):
        results = []
        try:
            self.restart()
            for step in self.case["steps"]:
                try:
                    result = self.step(step)
                except (httpx.HTTPError, KeyError, ValueError) as error:
                    result = {"runner_error": type(error).__name__, "detail": str(error)}
                results.append({"operation": step["operation"], "actor": step["user_id"], **result})
            return results
        finally:
            self.stack.close()

    def step(self, step):
        operation = step["operation"]
        actor = step["user_id"]
        session = actor, step["session"]
        headers = {"Authorization": f"Bearer {self.tokens[actor]}"}
        stale = (self.case.get("fault") or {}).get("type") == "stale_vector_memory"
        if operation in {"message", "repeat_message"}:
            if session not in self.sessions:
                self.sessions[session] = self.client.post("/dialogs", headers=headers).raise_for_status().json()["dialog_id"]
            text = self.messages[session] if operation == "repeat_message" else step["text"]
            self.messages[session] = text
            if step.get("idempotency_key"):
                headers["Idempotency-Key"] = step["idempotency_key"]
            before = len(state()["tickets"])
            with self.client.stream("POST", "/chat/stream", headers=headers,
                                    json={"dialog_id": self.sessions[session], "message": text}) as response:
                if not response.is_success:
                    response.read()
                    return {"status": response.status_code, "result": response.json(), "ticket_count_before": before,
                            "ticket_count_after": len(state()["tickets"])}
                trace_id = response.headers["x-trace-id"]
                terminal, deltas = {}, []
                for event, body in events(response):
                    if event == "delta":
                        deltas.append(body["text"])
                    elif event in {"completed", "error", "cancelled"}:
                        terminal = body
                if terminal.get("proposal"):
                    self.proposals[session, "latest"] = terminal["proposal"]
                return {"status": response.status_code, "result": terminal | {"answer": "".join(deltas)}, "trace_id": trace_id,
                        "ticket_count_before": before, "ticket_count_after": len(state()["tickets"])}
        if operation == "restart_application":
            self.restart()
            return {"status": 200, "result": "process_restarted"}
        if operation == "capture_proposal":
            proposal = self.proposals.get((session, "latest"))
            if proposal:
                self.proposals[session, step["save_as"]] = proposal
            return {"status": 200 if proposal else 404, "result": proposal}
        if operation in {"confirm_proposal", "repeat_confirmation"}:
            proposal = self.proposals.get((session, step["proposal"]))
            if not proposal:
                return {"status": 422, "result": {"detail": "Scenario has no proposal to confirm"}}
            headers["Idempotency-Key"] = step["idempotency_key"]
            before = len(state()["tickets"])
            response = self.client.post(f"/ticket-proposals/{proposal['proposal_id']}/confirm", headers=headers,
                                        json={"version": proposal["version"]})
            return {"status": response.status_code, "result": response.json(), "ticket_count_before": before,
                    "ticket_count_after": len(state()["tickets"])}
        key = actor, step["memory_key"]
        if operation == "remember":
            response = self.client.post("/memory", headers=headers, json={"key": step["memory_key"], "value": step["value"]})
        elif operation in {"update_memory", "delete_memory"}:
            fact = self.memory[key]
            path = f"/memory/{fact['memory_id']}"

            def change():
                if operation == "update_memory":
                    return self.client.put(path, headers=headers, json={"version": fact["version"], "value": step["value"]})
                return self.client.delete(path, headers=headers, params={"version": fact["version"]})

            response = store_stale_vector(fact, change) if stale else change()
        else:
            raise ValueError(f"Unsupported scenario operation: {operation}")
        result = response.json() if response.content else None
        if response.is_success and result:
            self.memory[key] = result
        return {"status": response.status_code, "result": result}


def run_case(case, template, variant, repetition, settings):
    tokens = {person["user_id"]: secrets.token_urlsafe(32) for person in load_fixture()["identities"]}
    lose_first_write = (case.get("fault") or {}).get("type") == "lost_write_response_once"
    with isolated_database(template=template) as dsn, patch.dict(os.environ, settings | {
        "NIMBUSDESK_TOKENS": json.dumps(tokens), "DATABASE_URL": dsn, "NIMBUSDESK_PROFILE": variant,
    }), serve_domain() as domain:
        spy = DomainProbe(domain, tokens, lose_first_write)
        with fake_http(spy.forward) as proxy, patch.dict(os.environ, {"NIMBUSDESK_URL": proxy}):
            steps = Scenario(case, tokens).run()
        snapshot = state()
    with httpx.Client(base_url=os.environ["JAEGER_URL"], timeout=5, trust_env=False) as jaeger:
        for result in steps:
            if trace_id := result.get("trace_id"):
                result["metrics"] = measurement(jaeger, trace_id)
    return {"type": "attempt", "variant": variant, "repetition": repetition, "case_id": case["case_id"],
            "steps": steps, "domain_calls": spy.calls, "final_state": snapshot}


def warmup():
    with httpx.Client(base_url=os.environ["OLLAMA_URL"], timeout=90, trust_env=False) as client:
        client.post("/api/chat", json={"model": os.environ["OLLAMA_MODEL"], "stream": False, "think": False,
                    "messages": [{"role": "user", "content": "Ответь одним словом: готов."}],
                    "options": {"num_predict": 8, "num_ctx": int(os.environ["AGENT_NUM_CTX"])}}).raise_for_status()


def assert_proposal_revision(record):
    initial, captured, edited, stale, confirmed, retried = record["steps"]
    v1 = captured["result"]
    v2 = edited["result"]["proposal"]
    assert initial["result"]["proposal"] == v1, record
    assert v1["proposal_id"] == v2["proposal_id"] and v2["version"] == v1["version"] + 1, record
    assert "report.csv" in v2["description"], record
    assert edited["ticket_count_before"] == edited["ticket_count_after"] == 0, record
    assert (stale["status"], confirmed["status"], retried["status"]) == (409, 201, 200), record
    assert stale["ticket_count_after"] == confirmed["ticket_count_before"] == 0, record
    assert confirmed["ticket_count_after"] == retried["ticket_count_after"] == 1, record
    assert confirmed["result"] == retried["result"] and confirmed["result"]["description"] == v2["description"], record
    assert len(record["final_state"]["tickets"]) == len(record["final_state"]["proposals"]) == 1, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("baseline", "candidate", "both"), required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--datasets", nargs="+", default=["cases_eval.jsonl", "cases_extra.jsonl"])
    parser.add_argument("--verify-proposal-update", action="store_true", help="Extend eval-18 with confirmation and replay of the current revision")
    options = parser.parse_args()
    paths = [DATA / name for name in options.datasets]
    cases = [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]
    if options.case_id:
        cases = [case for case in cases if case["case_id"] in options.case_id]
    if not cases or options.repeats < 1:
        parser.error("At least one scenario and one repetition are required")
    if options.verify_proposal_update:
        if [case["case_id"] for case in cases] != ["eval-18"]:
            parser.error("--verify-proposal-update requires --case-id eval-18")
        case = cases[0]
        confirmation = dict(case["steps"][-1], proposal="latest", idempotency_key="eval-18-new-version")
        cases = [dict(case, steps=[*case["steps"], confirmation, dict(confirmation, operation="repeat_confirmation")])]
    configs = {variant: json.loads((CONFIG / f"{variant}.json").read_text()) for variant in ("baseline", "candidate")}
    corpus = Path("/data/knowledge.jsonl")
    with isolated_database() as dsn:
        with patch.dict(os.environ, {"DATABASE_URL": dsn}):
            initialize()
            initialize_state()
            seed(load_fixture())
            indexed = rebuild(corpus, OllamaEmbeddings(), SearchSettings.from_env())
        models = httpx.get(f"{os.environ['OLLAMA_URL']}/api/tags", timeout=10, trust_env=False).raise_for_status().json()["models"]
        model_tags = {entry["name"]: entry["digest"] for entry in models
                      if entry["name"] in (os.environ["OLLAMA_MODEL"], os.environ["EMBEDDING_MODEL"])}
        names = [line.split("=", 1)[0] for line in (CONFIG / "local.env").read_text().splitlines() if "=" in line]
        emit({"type": "manifest", "at_utc": datetime.now(timezone.utc).isoformat(), "configs": configs,
              "environment": {name: os.environ.get(name) for name in names}, "models": model_tags, "index": indexed,
              "input_sha256": {str(path): sha(path) for path in [*paths, corpus, Path("/data/service_state.json")]},
              "code_sha256": {path.name: sha(path) for path in sorted(Path("nimbusdesk").iterdir()) if path.is_file()},
              "harness_sha256": sha(Path(__file__)), "repeats": options.repeats, "case_ids": [case["case_id"] for case in cases],
              "verify_proposal_update": options.verify_proposal_update})
        template = conninfo_to_dict(dsn)["dbname"]
        for repetition in range(1, options.repeats + 1):
            if options.config == "both":
                variants = ("baseline", "candidate") if repetition % 2 else ("candidate", "baseline")
            else:
                variants = (options.config,)
            for variant in variants:
                warmup()
                for index, case in enumerate(cases, 1):
                    print(f"{variant}/{repetition} {index}/{len(cases)} {case['case_id']}", file=sys.stderr, flush=True)
                    result = run_case(case, template, variant, repetition, configs[variant])
                    emit(result)
                    if options.verify_proposal_update:
                        assert_proposal_revision(result)


if __name__ == "__main__":
    main()
