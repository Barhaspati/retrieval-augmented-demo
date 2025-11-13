"""Language model utilities."""
from __future__ import annotations

import json
from typing import Any, Dict

from langchain.chat_models.base import BaseChatModel
from langchain.schema import HumanMessage, SystemMessage
from langchain_community.chat_models import ChatOpenAI, ChatOllama

from . import config


def get_chat_model(model_name: str | None = None) -> BaseChatModel:
    """Return a configured chat model for the active backend."""
    backend = config.LLM_BACKEND
    model_id = model_name or config.DEFAULT_MODEL

    if backend == "openai":
        return ChatOpenAI(model=model_id, temperature=0)
    if backend == "ollama":
        return ChatOllama(
            model=model_id,
            temperature=0,
            base_url=config.OLLAMA_BASE_URL,
            format="json",
        )
    raise ValueError(f"Unsupported LLM backend: {backend}")


def ask_json(model: BaseChatModel, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Ask *model* to answer the *user_prompt* and parse JSON output."""
    response = model([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    content = response.content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and start < end:
            candidate = content[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Model returned invalid JSON: {content}") from exc
        raise ValueError(f"Model returned invalid JSON: {content}")
