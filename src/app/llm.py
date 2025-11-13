"""Language model utilities."""
from __future__ import annotations

import json
from typing import Any, Dict

from langchain.chat_models.base import BaseChatModel
from langchain.schema import HumanMessage, SystemMessage
from langchain_community.chat_models import ChatOpenAI, ChatOllama

from . import config
from .ollama_utils import ensure_ollama_available


def get_chat_model(model_name: str | None = None) -> BaseChatModel:
    """Return a configured chat model for the active backend."""
    backend = config.LLM_BACKEND
    model_id = model_name or config.DEFAULT_MODEL

    if backend == "openai":
        return ChatOpenAI(model=model_id, temperature=0)
    if backend == "ollama":
        ensure_ollama_available()
        return ChatOllama(
            model=model_id,
            temperature=0,
            base_url=config.OLLAMA_BASE_URL,
            format="json",
            timeout=config.OLLAMA_REQUEST_TIMEOUT,
        )
    raise ValueError(f"Unsupported LLM backend: {backend}")


def _coerce_text(value: Any) -> str:
    """Best-effort conversion of model payload fragments to text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="ignore")
    if isinstance(value, dict):
        if "content" in value:
            return _coerce_text(value.get("content"))
        if "text" in value:
            return _coerce_text(value.get("text"))
        return ""
    if isinstance(value, list):
        return "".join(_coerce_text(item) for item in value)
    return str(value)


def _attempt_parse_json(candidate: Any) -> Dict[str, Any] | None:
    """Return parsed JSON from *candidate* when possible."""
    if candidate is None:
        return None
    if isinstance(candidate, dict):
        return candidate
    if isinstance(candidate, list):
        # If the model returned a list, wrap it in a dict for consistency.
        return {"items": candidate}
    text = _coerce_text(candidate).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and start < end:
            snippet = text[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                return None
        return None


def ask_json(model: BaseChatModel, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Ask *model* to answer the *user_prompt* and parse JSON output."""
    response = model([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    primary = getattr(response, "content", None)
    parsed = _attempt_parse_json(primary)
    if parsed is not None:
        return parsed

    # Some models (e.g. ChatOllama) place the payload inside additional kwargs.
    extras = getattr(response, "additional_kwargs", {}) or {}
    for key in ("message", "content", "response"):
        if key in extras:
            parsed = _attempt_parse_json(extras[key])
            if parsed is not None:
                return parsed

    metadata = getattr(response, "response_metadata", {}) or {}
    if metadata:
        parsed = _attempt_parse_json(metadata.get("content"))
        if parsed is not None:
            return parsed

    raise ValueError("Model returned no JSON content in the response.")
