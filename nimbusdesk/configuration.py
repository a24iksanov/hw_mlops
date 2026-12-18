import hashlib
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

PACKAGE = Path(__file__).resolve().parent
PROFILES = PACKAGE.parent / "config"


class AgentConfiguration(BaseModel):
    model_config = ConfigDict(frozen=True)

    profile: Literal["baseline", "candidate"]
    rag_query_mode: Literal["generated", "generated_and_user"]
    revision: str
    code_sha256: str
    prompt_sha256: str
    tool_schema_sha256: str
    corpus_sha256: str
    model: str
    embedding_model: str


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(value) -> str:
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def resolve_profile() -> tuple[str, str]:
    modes = {name: json.loads((PROFILES / f"{name}.json").read_text())["RAG_QUERY_MODE"]
             for name in ("baseline", "candidate")}
    name = os.environ.get("NIMBUSDESK_PROFILE")
    override = os.environ.get("RAG_QUERY_MODE")
    if not name:
        name = next((name for name, mode in modes.items() if mode == override), "baseline")
    if name not in modes or (override is not None and modes[name] != override):
        raise ValueError("Invalid profile or RAG_QUERY_MODE conflicts with the selected profile")
    return name, modes[name]


def load_configuration(tool_schemas) -> AgentConfiguration:
    profile, mode = resolve_profile()
    settings = {line.split("=", 1)[0]: os.environ.get(line.split("=", 1)[0])
                for line in (PROFILES / "local.env").read_text().splitlines() if "=" in line}
    files = {path.name: sha(path.read_bytes()) for path in PACKAGE.iterdir() if path.is_file()}
    path = Path("/data/knowledge.jsonl")
    corpus = path if path.is_file() else PACKAGE.parent / "data/knowledge.jsonl"
    metadata = {
        "profile": profile, "rag_query_mode": mode, "code_sha256": fingerprint(files),
        "prompt_sha256": fingerprint({name: files[name] for name in ("agent_prompt.txt", "ollama_chat.py")}),
        "tool_schema_sha256": fingerprint(tool_schemas), "corpus_sha256": sha(corpus.read_bytes()),
        "model": os.environ["OLLAMA_MODEL"], "embedding_model": os.environ["EMBEDDING_MODEL"],
    }
    return AgentConfiguration(**metadata, revision=fingerprint({"components": metadata, "settings": settings}))
