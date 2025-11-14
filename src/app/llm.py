"""Language model utilities powered by LlamaIndex."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict

from llama_index.core import Settings
from llama_index.llms.ollama import Ollama

from . import config
from .embeddings import get_embed_model
from .ollama_utils import ensure_ollama_available


ANSWER_SYSTEM_PROMPT = """You are an expert analyst that answers questions using the provided context payload.
The payload is JSON containing the user's question, an array of context snippets, and structured
knowledge. The knowledge object contains a `challenges` array plus, when relevant, a
`comparison` block that summarises differences between challenges, a `graph` section with
knowledge-graph summaries, and a `locations` list with extracted filesystem paths and inferred
operating systems.
Return a JSON object with the following schema:
{
  "answer": string,  // clear and direct answer or "unknown"
  "confidence": number,  // value between 0 and 1
  "missing_info": string[]  // list of gaps required to answer fully, empty if none
}
Use only information that appears in the snippets or structured knowledge. If the snippets do not contain enough data,
set "answer" to "unknown", set "confidence" to 0.0, and describe what is missing in "missing_info".
When multiple challenges are referenced, summarise each challenge separately and clearly explain
how they differ using the comparison hints. Provide a grounded answer that explicitly contrasts the
relevant concepts. When the user asks about locations or operating systems, rely on the provided
path hints and state the exact path along with any available OS inference. Respond with valid JSON only."""

COMPLETENESS_SYSTEM_PROMPT = """You evaluate whether the retrieved snippets are sufficient for a question.
The payload is JSON containing the question, snippet list, and retrieval statistics.
Respond with JSON of the form:
{
  "completeness": "high" | "medium" | "low",
  "confidence": number,  // 0-1 estimate of your judgement
  "gaps": string[],  // specific missing perspectives or details
  "enrichment_sources": string[]  // suggested locations or data types to gather next
}
Base your assessment strictly on the snippets and their coverage."""

FOLLOWUP_SYSTEM_PROMPT = """You help an assistant decide whether to ask the user for clarification or more data.
You are given a JSON payload containing the user's original question, the assistant's
proposed answer, completeness assessment, and any structured knowledge that was
available. Reply with JSON using this schema:
{
  "should_ask": boolean,
  "questions": string[],
  "justification": string
}
Only set "should_ask" to true when clarification would materially improve the
answer or fill the listed gaps. Generate concise, specific follow-up questions
that reference the missing information. When no follow-up is necessary return
false with an empty question list and a short justification."""

QUESTION_REWRITE_SYSTEM_PROMPT = """You transform conversational user questions into standalone retrieval queries.
Input: JSON with fields `question` (string) and `history` (array of chat messages
with `role` and `content`). Messages are ordered chronologically. Your job is to
resolve pronouns and shorthand using the history so the rewritten question can
be understood without prior context.

Respond with JSON of the form:
{
  "rewritten_question": string,  // standalone question for retrieval
  "changed": boolean,            // true if you modified the text meaningfully
  "justification": string        // short note explaining the rewrite decision
}

Keep domain terminology intact. If no rewrite is required, return the original
question, set `changed` to false, and explain why in the justification."""


@lru_cache(maxsize=1)
def get_chat_model(model_name: str | None = None) -> Ollama:
    """Return a configured Ollama chat model."""
    ensure_ollama_available()
    return Ollama(
        model=model_name or config.DEFAULT_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        request_timeout=config.OLLAMA_REQUEST_TIMEOUT,
    )


def configure_llamaindex() -> None:
    """Apply shared LlamaIndex settings for embeddings and chunking."""
    Settings.llm = get_chat_model()
    Settings.embed_model = get_embed_model()
    Settings.chunk_size = config.CHUNK_SIZE
    Settings.chunk_overlap = config.CHUNK_OVERLAP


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


def ask_json(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Ask the configured LLM for JSON output and parse the response."""
    model = get_chat_model()
    prompt = f"{system_prompt.strip()}\n\n{user_prompt.strip()}"
    response = model.complete(prompt)

    parsed = _attempt_parse_json(getattr(response, "text", None))
    if parsed is not None:
        return parsed

    parsed = _attempt_parse_json(getattr(response, "raw", None))
    if parsed is not None:
        return parsed

    extras = getattr(response, "additional_kwargs", {}) or {}
    for key in ("message", "content", "response"):
        if key in extras:
            parsed = _attempt_parse_json(extras[key])
            if parsed is not None:
                return parsed

    raise ValueError("Model returned no JSON content in the response.")
