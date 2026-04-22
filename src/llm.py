"""LLM client for OpenRouter (Grok 4.1 Fast by default).

Uses the OpenAI SDK pointed at OpenRouter's OpenAI-compatible endpoint.
Reasoning is always on — `chat` / `chat_json` return the assistant content
alongside the model's reasoning trace so callers can surface it.
Sync-only: Streamlit runs each script top-to-bottom on one thread.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, NamedTuple

from openai import OpenAI

from src.config import get_settings

logger = logging.getLogger(__name__)


class ChatResult(NamedTuple):
    content: str
    reasoning: str


class JsonChatResult(NamedTuple):
    data: dict[str, Any]
    reasoning: str


@lru_cache
def get_llm_client() -> OpenAI:
    settings = get_settings()
    if not settings.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")
    return OpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=settings.OPENROUTER_API_KEY,
    )


def chat(
    messages: list[dict[str, Any]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    model: str | None = None,
) -> ChatResult:
    """Single chat completion with reasoning enabled."""
    settings = get_settings()
    client = get_llm_client()

    kwargs: dict[str, Any] = {
        "model": model or settings.LLM_MODEL,
        "messages": messages,
        "extra_body": {"reasoning": {"enabled": True}},
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    response = client.chat.completions.create(**kwargs)
    message = response.choices[0].message
    return ChatResult(
        content=message.content or "",
        reasoning=_extract_reasoning(message),
    )


def chat_json(
    messages: list[dict[str, Any]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> JsonChatResult:
    """Chat completion parsed as JSON. Strips ```json fences if present."""
    result = chat(messages, temperature=temperature, max_tokens=max_tokens)
    content = result.content.strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        logger.error("LLM returned invalid JSON: %s", content[:500])
        raise ValueError(f"LLM returned invalid JSON: {e}") from e

    return JsonChatResult(data=data, reasoning=result.reasoning)


def _extract_reasoning(message: Any) -> str:
    # OpenRouter returns reasoning either as `message.reasoning` (string) or
    # `message.reasoning_details` (list of blocks, shape varies by model).
    direct = getattr(message, "reasoning", None)
    if isinstance(direct, str) and direct.strip():
        return direct

    data = message.model_dump() if hasattr(message, "model_dump") else {}
    details = data.get("reasoning_details")
    if isinstance(details, list):
        parts = [
            d.get("text", "")
            for d in details
            if isinstance(d, dict) and d.get("text")
        ]
        if parts:
            return "\n".join(parts)
    return ""
