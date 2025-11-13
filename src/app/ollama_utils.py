"""Shared helpers for interacting with a local Ollama service."""
from __future__ import annotations

import requests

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
