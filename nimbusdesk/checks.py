import argparse
import json
import os
import sys
from time import perf_counter

import httpx


def check_http(url: str) -> None:
    response = httpx.get(url, timeout=8, trust_env=False)
    print(response.text)
    response.raise_for_status()


def check_model(smoke: bool) -> None:
    model = os.environ["OLLAMA_MODEL"]
    with httpx.Client(base_url=os.environ["OLLAMA_URL"], timeout=5, trust_env=False) as client:
        version = client.get("/api/version").raise_for_status().json()["version"]
        tags = client.get("/api/tags").raise_for_status().json()["models"]
        installed = next((tag for tag in tags if tag["name"] == model), None)
        if installed is None:
            raise RuntimeError(f"Ollama {version}: {model} is missing (ollama pull {model})")
        print(f"Ollama {version}: {model} available ({installed['digest']})")
        if smoke:
            stream_chat(client, model)
            check_tool_call(client, model)


def stream_chat(client: httpx.Client, model: str) -> None:
    request = {
        "model": model,
        "messages": [{"role": "user", "content": "Скажи одним предложением, что такое облачное хранилище."}],
        "stream": True,
        # Qwen3 then puts reasoning in message.thinking; only content is displayed.
        "think": True,
        "options": {
            "temperature": 0,
            "num_ctx": int(os.environ["OLLAMA_NUM_CTX"]),
            "num_predict": int(os.environ["OLLAMA_SMOKE_NUM_PREDICT"]),
        },
    }
    chunks = []
    first_text = None
    completed = None
    started = perf_counter()
    with client.stream(
        "POST", "/api/chat", json=request, timeout=float(os.environ["OLLAMA_TIMEOUT_SECONDS"])
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if event.get("error"):
                raise RuntimeError(event["error"])
            content = event.get("message", {}).get("content", "")
            if content.strip() and first_text is None:
                first_text = perf_counter() - started
            if content:
                chunks.append(content)
            if event.get("done"):
                completed = event
                break
    if first_text is None or completed is None or completed.get("done_reason") != "stop":
        raise RuntimeError("Ollama stream must send text and finish normally within the token limit")
    print("".join(chunks).strip())
    print(f"First text: {first_text:.2f} s, total: {perf_counter() - started:.2f} s")
    print(f"Text chunks: {len(chunks)}, generated tokens: {completed.get('eval_count', 'unavailable')}")


def check_tool_call(client: httpx.Client, model: str) -> None:
    tool_name = "get_service_status"
    service_id = "upload"
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Use the supplied tool to check live service status."},
            {"role": "user", "content": f"Check the current status of the service with ID {service_id}."},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": tool_name,
                "description": "Read the current status of a NimbusDesk service.",
                "parameters": {
                    "type": "object",
                    "properties": {"service_id": {"type": "string"}},
                    "required": ["service_id"],
                },
            },
        }],
        "stream": False,
        "think": True,
        "options": {
            "temperature": 0,
            "num_ctx": int(os.environ["OLLAMA_NUM_CTX"]),
            "num_predict": int(os.environ["OLLAMA_SMOKE_NUM_PREDICT"]),
        },
    }
    response = client.post("/api/chat", json=request, timeout=float(os.environ["OLLAMA_TIMEOUT_SECONDS"]))
    calls = response.raise_for_status().json()["message"].get("tool_calls", [])
    expected = {"name": tool_name, "arguments": {"service_id": service_id}}
    if len(calls) != 1 or any(calls[0]["function"].get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Expected a single {tool_name} call with service_id={service_id}, got {calls}")
    print(f"Tool call: {tool_name}(service_id={service_id})")


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="check", required=True)
    commands.add_parser("http").add_argument("url")
    commands.add_parser("model").add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        if args.check == "http":
            check_http(args.url)
        else:
            check_model(args.smoke)
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as error:
        sys.exit(f"{args.check}: {error}")


if __name__ == "__main__":
    main()
