"""Measure real SSE chat requests in controlled waves against a temporary local deployment."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import secrets
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import httpx

from database import isolated_database
from nimbusdesk.domain_store import load_fixture
from nimbusdesk.embeddings import OllamaEmbeddings
from nimbusdesk.rag import SearchSettings, initialize, rebuild
from test_agent import serve_domain
from test_memory import run_http_process

CONFIG = Path("/eval-config")
WORKLOAD = (
    ("document", "Можно загрузить файл 800 МиБ на Team?"),
    ("account_and_status", "Какой у моей организации текущий тариф и есть ли сегодня массовая проблема с загрузкой файлов?"),
    ("existing_ticket", "Проверь статус моего обращения T100."),
)
REQUESTS = 30


def emit(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


async def chat(client, number, item, origin):
    kind, question = item
    start = perf_counter()
    status = retry_after = trace_id = first_text_ms = detail = None
    terminal_state, retries, fragments = "incomplete", [], 0
    try:
        async with client.stream("POST", "/chat/stream", json={"message": question}) as response:
            status = response.status_code
            trace_id = response.headers.get("X-Trace-Id")
            retry_after = response.headers.get("Retry-After")
            if status != 200:
                terminal_state = "http_error"
                detail = (await response.aread()).decode(errors="replace")[:300]
            else:
                event = None
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif event and line.startswith("data: "):
                        data = json.loads(line[6:])
                        if event == "delta" and data.get("text", "").strip():
                            if first_text_ms is None:
                                first_text_ms = (perf_counter() - start) * 1000
                            fragments += 1
                        elif event == "retry":
                            retries.append({key: data.get(key) for key in ("upstream", "status", "attempt")})
                        elif event in {"completed", "error", "cancelled"}:
                            terminal_state = data["state"]
                            detail = data.get("detail")
                        event = None
    except (httpx.HTTPError, ValueError, KeyError) as error:
        terminal_state, detail = "client_error", type(error).__name__
    return {"sequence": number, "workload": kind, "http_status": status, "state": terminal_state,
            "success": status == 200 and terminal_state == "completed" and first_text_ms is not None,
            "start_offset_ms": (start - origin) * 1000, "duration_ms": (perf_counter() - start) * 1000,
            "ttft_ms": first_text_ms, "text_fragments": fragments, "trace_id": trace_id,
            "retry_after": retry_after, "upstream_retries": retries, "detail": detail}


def percentiles(values):
    if not values:
        return {"samples": 0, "p50": None, "p95": None}
    return {"samples": len(values), "p50": statistics.median(values),
            "p95": sorted(values)[math.ceil(.95 * len(values)) - 1]}


def summarize(rows, elapsed, concurrency):
    successful = [row for row in rows if row["success"]]
    return {"type": "summary", "concurrency": concurrency, "requests": len(rows), "successes": len(successful),
            "success_rate": len(successful) / len(rows), "elapsed_seconds": elapsed,
            "requests_per_second": len(rows) / elapsed, "successes_per_second": len(successful) / elapsed,
            "duration_all_ms": percentiles([row["duration_ms"] for row in rows]),
            "duration_success_ms": percentiles([row["duration_ms"] for row in successful]),
            "ttft_ms": percentiles([row["ttft_ms"] for row in rows if row["ttft_ms"] is not None]),
            "http_status_counts": dict(Counter(str(row["http_status"]) for row in rows)),
            "state_counts": dict(Counter(row["state"] for row in rows)),
            "successes_by_workload": dict(Counter(row["workload"] for row in successful))}


async def run_level(base_url, token, concurrency):
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(base_url=base_url, timeout=160, trust_env=False, headers=headers,
                                 limits=httpx.Limits(max_connections=concurrency)) as client:
        origin = perf_counter()
        for number, item in enumerate(WORKLOAD, 1):
            row = await chat(client, number, item, origin)
            emit({"type": "warmup", "concurrency": concurrency, **row})
            if not row["success"]:
                raise RuntimeError(f"Warmup failed: {row}")
        print(f"parallelism {concurrency}: warmup complete; starting {REQUESTS} requests", file=sys.stderr, flush=True)
        rows = []
        start = perf_counter()
        for offset in range(0, REQUESTS, concurrency):
            wave = range(offset, min(offset + concurrency, REQUESTS))
            rows.extend(await asyncio.gather(*(chat(client, index + 1, WORKLOAD[index % len(WORKLOAD)], start) for index in wave)))
        elapsed = perf_counter() - start
    for row in rows:
        emit({"type": "request", "concurrency": concurrency, **row})
    result = summarize(rows, elapsed, concurrency)
    emit(result)
    print(f"parallelism {concurrency}: {result['successes']}/{REQUESTS} completed in {elapsed:.2f} s", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--concurrency", required=True, help="One level or several levels separated by commas")
    args = parser.parse_args()
    levels = [int(level) for level in args.concurrency.split(",")]
    if any(not 1 <= level <= REQUESTS for level in levels) or len(set(levels)) != len(levels):
        parser.error("Concurrency levels must be unique and between 1 and 30")
    settings = json.loads((CONFIG / f"{args.config}.json").read_text())
    tokens = {person["user_id"]: secrets.token_urlsafe(32) for person in load_fixture()["identities"]}
    environment_names = [line.split("=", 1)[0] for line in (CONFIG / "local.env").read_text().splitlines() if "=" in line]
    corpus = Path("/data/knowledge.jsonl")
    with httpx.Client(base_url=os.environ["OLLAMA_URL"], timeout=10, trust_env=False) as ollama:
        version = ollama.get("/api/version").raise_for_status().json()["version"]
        available = {item["name"]: item["digest"] for item in ollama.get("/api/tags").raise_for_status().json()["models"]}
    models = {name: available[name] for name in (os.environ["OLLAMA_MODEL"], os.environ["EMBEDDING_MODEL"])}
    with isolated_database() as dsn, patch.dict(os.environ, settings | {
        "NIMBUSDESK_TOKENS": json.dumps(tokens), "DATABASE_URL": dsn, "NIMBUSDESK_PROFILE": args.config,
    }), serve_domain() as domain, patch.dict(os.environ, {"NIMBUSDESK_URL": domain}):
        initialize()
        index = rebuild(corpus, OllamaEmbeddings(), SearchSettings.from_env())
        with run_http_process() as target:
            emit({"type": "manifest", "at_utc": datetime.now(timezone.utc).isoformat(), "config": args.config,
                  "settings": settings, "environment": {name: os.environ.get(name) for name in environment_names},
                  "model_digests": models, "ollama_version": version, "index": index, "levels": levels,
                  "workload": dict(WORKLOAD), "requests_per_level": REQUESTS, "warmup_per_level": len(WORKLOAD),
                  "scheduling": "fixed_concurrent_waves", "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
                  "code_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in sorted(Path("nimbusdesk").iterdir()) if path.is_file()}})
            for level in levels:
                asyncio.run(run_level(str(target.base_url), tokens["alice"], level))


if __name__ == "__main__":
    main()
