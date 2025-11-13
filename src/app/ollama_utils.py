"""Shared helpers for interacting with a local Ollama service."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Dict, List, Sequence

import requests
from langchain_core.embeddings import Embeddings

from . import config


class OllamaUnavailable(RuntimeError):
    """Raised when the Ollama service cannot be reached."""


def ensure_ollama_available() -> None:
    """Verify that the configured Ollama endpoint is reachable."""
    url = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/tags"
    try:
        response = requests.get(
            url,
            timeout=(config.OLLAMA_CONNECT_TIMEOUT, config.OLLAMA_REQUEST_TIMEOUT),
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:  # pragma: no cover - network
        raise OllamaUnavailable(
            "Unable to reach the Ollama service. Ensure `ollama serve` is running "
            f"and accessible at {config.OLLAMA_BASE_URL}."
        ) from exc


@dataclass
class OllamaTextEmbeddings(Embeddings):
    """Minimal embedding client that talks directly to Ollama's HTTP API."""

    model: str
    base_url: str
    connect_timeout: float
    read_timeout: float
    embed_instruction: str = "passage: "
    query_instruction: str = "query: "
    headers: Dict[str, str] | None = None

    @property
    def _endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/api/embeddings"

    def _request_embedding(self, prompt: str) -> List[float]:
        payload = {"model": self.model, "prompt": prompt}
        headers = {"Content-Type": "application/json", **(self.headers or {})}
        try:
            response = requests.post(
                self._endpoint,
                json=payload,
                headers=headers,
                timeout=(self.connect_timeout, self.read_timeout),
            )
            response.raise_for_status()
        except requests.exceptions.Timeout as exc:  # pragma: no cover - network
            raise OllamaUnavailable(
                "Timed out while waiting for Ollama to return embeddings. "
                "Confirm the service is responsive or increase APP_OLLAMA_REQUEST_TIMEOUT."
            ) from exc
        except requests.exceptions.ConnectionError as exc:  # pragma: no cover - network
            raise OllamaUnavailable(
                "Failed to connect to the Ollama embedding endpoint. "
                "Ensure the service is running locally and reachable."
            ) from exc
        except requests.exceptions.RequestException as exc:  # pragma: no cover - defensive
            raise RuntimeError(f"Ollama embedding request failed: {exc}") from exc

        try:
            data = response.json()
        except ValueError as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                "Received a non-JSON response from Ollama while requesting embeddings."
            ) from exc

        embedding: Sequence[float] | None = None
        if isinstance(data, dict):
            if "embedding" in data:
                embedding = data.get("embedding")
            elif "embeddings" in data:
                values = data.get("embeddings")
                if isinstance(values, Iterable):
                    iterator = iter(values)
                    embedding = next(iterator, None)

        if embedding is None:
            raise RuntimeError(
                "Ollama response did not include embedding data. "
                "Double-check that the configured model supports embeddings."
            )

        return list(map(float, embedding))

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        prompts = [f"{self.embed_instruction}{text}" for text in texts]
        return [self._request_embedding(prompt) for prompt in prompts]

    def embed_query(self, text: str) -> List[float]:
        prompt = f"{self.query_instruction}{text}"
        return self._request_embedding(prompt)
