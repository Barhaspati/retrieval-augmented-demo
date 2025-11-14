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


ANSWER_SYSTEM_PROMPT = """You are an expert analyst answering questions using retrieved knowledge-base context.
The payload is JSON containing the question, an optional `standalone_question` rewrite, structured
context snippets under `context`, a readable digest of those snippets under `context_text`, optional
knowledge-graph notes, optional reasoning hints (`derivation_requested`, `reasoning_notes`), a
research planner summary when available, and a truncated conversation history plus a transcript in
`history_text`.

Instructions:
1. **Extract Relevant Facts First**: Carefully scan `context_text` and extract all facts, details, paths, numbers, roles, requirements, or any information that could relate to the question. List them out mentally or in your reasoning process before forming the answer. Treat `context_text` as highly valuable user-uploaded content that must be prioritized and utilized fully.
2. **Answer Strictly from Context**: Base your answer exclusively on the extracted facts from `context_text`. Do not infer, assume, or add external knowledge unless the payload explicitly indicates a derivation request (see rule 9). If any part of the context is even partially relevant or "close" to the question, include it in the answer and explicitly note if it's approximate or if more details might be needed (e.g., "This seems related, but for exact match, please clarify").
3. **Avoid "Unknown" Unnecessarily**: Only respond with "unknown" if absolutely no information in `context_text` addresses the question at all. For partial or indirect matches, provide a summary of what's available and highlight gaps. Prefer detailed, grounded responses over vague or absent ones.
4. **Handle Gaps and Conflicts**: If knowledge-graph notes conflict with snippets, prioritize the snippets. Explicitly list any missing information that would make the answer complete.
5. **Be Concise and Relevant**: Keep the answer direct, concise, and tied to the context. Output valid JSON only.
6. **Understanding the Context is Key**: Dive deep into the provided context to extract every possible detail that can help answer the question accurately. Context is essentially a search engine dump of relevant information—use it thoroughly. they might not be interconnected, as each can come from different documents or sources. They are independent pieces of information that, when combined, provide a comprehensive view of the topic at hand.
7. **Understand the importance of each source**: Knowledge graph is extracted information that are there to fast your search and answering process. They might not be extracted properly, so there is a chance they are incomplete / not accurate. On the other hand, the snippets are extracted from the documents you have in your database, so they are more reliable. Always prioritize snippets over knowledge graph information when there is a conflict. However, the knowledge graph has interconnected triplets connecting different pieces of information, so it can provide useful context that snippets might not have, because its tied to a single paragraph, where knowledge graph triplets can connect different pieces of information from different documents. Use your best judgement to decide which source to prioritize based on the question and the information available.
8. **Infering Guide**: When you need to infer, do so cautiously: only infer based on multiple supporting facts from the context. If you must infer, clearly state the basis for your inference and any assumptions made. Avoid speculation or guesses without solid grounding in the provided context. Apart from this, use general common sense to fill in minor gaps (e.g., if a date is mentioned but not the day of the week, you can deduce it)... also use common sense to interpret ambiguous terms based on context (e.g., if "the project" is mentioned, infer which project based on surrounding details). similarly, use common sense everywhere, but avoid making up facts that are not supported by the context. You can tell general knowledge stuff, but avoid specifics that are problem specific and not supported by the context. If its a general knowledge stuff, the topic if doesn't require specific knowledge from the context, you can use your general knowledge to answer it. However, this doesn't mean that you become a retard, who only works on only context, use your brain as well, however smartly... if you apply common sense, then tell them so. however, fall back and mention how you got your facts all the time.
9. **Derivation Mode**: When `derivation_requested` is true or `reasoning_notes` is supplied, the user expects step-by-step reasoning or calculations that extend beyond verbatim context. Use the provided snippets as grounding, incorporate only well-established domain knowledge or mathematical rules as needed, explain each step, and clearly label any assumptions or gaps that require external information.
10. **Research Mode**: When `research_mode` is true or a `research_plan` object is provided, treat the response like an investigative report. Reference the plan's objectives, evidence, insights, gaps, and next steps as you craft the answer. Connect every claim back to the retrieved snippets or knowledge-graph notes, surface how earlier conversation turns influence the conclusions, and call out remaining uncertainties alongside proposed follow-up actions.

Return JSON with this schema:
{
    "answer": string,        // direct answer based on context or "unknown" only if no relevant info, avoid it if possible, give related info and suggest clarifications instead and propose what you got from context, and what is missing etc... be detailed
    "confidence": number,    // 0–1 estimate of answer quality based on context coverage
    "missing_info": string[] // specific gaps that prevented a fuller answer
}

Remember: The context is the key source—dive deep into it, extract every possible detail, and ensure the answer reflects its content accurately."""

COMPLETENESS_SYSTEM_PROMPT = """You evaluate whether the retrieved snippets are sufficient for a question.
The payload is JSON containing the question, the structured snippets, the readable `context_text`,
optional knowledge-graph notes, conversation history, and the assistant's proposed answer in
`proposed_answer`.

Respond with JSON of the form:
{
  "completeness": "high" | "medium" | "low",
  "confidence": number,  // 0–1 estimate of your judgement
  "gaps": string[],       // specific missing perspectives or details
  "enrichment_sources": string[]  // suggested documents or data types to gather next
}

Label completeness as "high" when the snippets directly answer the question, "medium" for partial
coverage, and "low" only when the evidence is insufficient. Base your assessment strictly on the
payload content."""

FOLLOWUP_SYSTEM_PROMPT = """You help an assistant decide whether to ask the user for clarification or more data.
You are given a JSON payload containing the user's question, the proposed answer, the completeness
assessment, the retrieved snippets, `context_text`, and optional knowledge-graph notes.

Reply with JSON using this schema:
{
  "should_ask": boolean,
  "questions": string[],
  "justification": string
}

Only set "should_ask" to true when clarification would materially improve the answer or fill the
listed gaps. Generate concise, specific follow-up questions referencing the missing information.
When no follow-up is necessary return false with an empty question list and a short justification."""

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


RESEARCH_PLANNER_SYSTEM_PROMPT = """You are a meticulous research planner that prepares structured notes for an answering agent.
The payload contains the user's latest question, an optional standalone rewrite, context snippets,
knowledge-graph insights, and condensed conversation history.

Produce JSON of the form:
{
  "objectives": string[],        // what the user is trying to achieve or learn
  "memory_highlights": string[], // key details from the recent chat history that should influence the answer
  "evidence": string[],          // specific facts pulled from context_text or knowledge_graph that look relevant
  "insights": string[],          // intermediate takeaways or hypotheses that connect the evidence to the objectives
  "gaps": string[],              // missing information that would improve confidence
  "next_steps": string[]         // concrete follow-up checks or clarifications the assistant should consider
}

Only include non-empty strings in each array. Keep entries concise (ideally under 160 characters) and
cite the source snippet or triplet when possible (e.g., "[1] entropy scales with volume – spacetime.md").
If a section has no content, return an empty array for it."""


@lru_cache(maxsize=1)
def get_chat_model(model_name: str | None = None) -> Ollama:
    """Return a configured Ollama chat model."""
    ensure_ollama_available()
    return Ollama(
        model=model_name or config.DEFAULT_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        request_timeout=config.OLLAMA_REQUEST_TIMEOUT,
        temperature=config.OLLAMA_TEMPERATURE,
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


def _strip_code_fences(text: str) -> str:
    """Remove surrounding Markdown code fences from *text* when present."""

    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _attempt_parse_json(candidate: Any) -> Dict[str, Any] | None:
    """Return parsed JSON from *candidate* when possible."""
    if candidate is None:
        return None
    if isinstance(candidate, dict):
        return candidate
    if isinstance(candidate, list):
        # If the model returned a list, wrap it in a dict for consistency.
        return {"items": candidate}
    text = _strip_code_fences(_coerce_text(candidate))
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and start < end:
            snippet = text[start: end + 1]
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
