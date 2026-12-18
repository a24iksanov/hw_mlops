import math
import os

import httpx

from nimbusdesk.reliability import RequestBudget, request_json


class EmbeddingUnavailable(RuntimeError):
    pass


class OllamaEmbeddings:
    def __init__(self) -> None:
        self.model = os.environ["EMBEDDING_MODEL"]
        self.dimensions = int(os.environ["EMBEDDING_DIMENSIONS"])
        self.url = os.environ["OLLAMA_URL"].rstrip("/")
        self.timeout = float(os.environ["EMBEDDING_TIMEOUT_SECONDS"])
        self.budget = None

    def digest(self) -> str:
        try:
            response = request_json("GET", f"{self.url}/api/tags", timeout=5,
                                    budget=self.budget or RequestBudget(), upstream="ollama_tags")
            models = response.json()["models"]
            for entry in models:
                if entry["name"] == self.model:
                    return entry["digest"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            raise EmbeddingUnavailable("Cannot read the Ollama embedding model list") from error
        raise EmbeddingUnavailable(f"Embedding model missing: run ollama pull {self.model}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = request_json(
                "POST", f"{self.url}/api/embed",
                json={"model": self.model, "input": texts, "truncate": False},
                timeout=self.timeout,
                budget=self.budget or RequestBudget(), upstream="ollama_embed",
            )
            vectors = response.json()["embeddings"]
            if len(vectors) != len(texts) or any(
                len(vector) != self.dimensions or not all(math.isfinite(value) for value in vector)
                or not any(vector) for vector in vectors
            ):
                raise ValueError("Invalid embeddings")
            return vectors
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            raise EmbeddingUnavailable("Ollama failed to return valid embeddings") from error
