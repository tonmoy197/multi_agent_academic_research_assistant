"""
researchpilot/utils/llm_client.py
──────────────────────────────────
Thin wrapper around OpenAI and Anthropic APIs.
All agents call chat_completion() — never touch SDKs directly.
"""

from __future__ import annotations

from tenacity import retry, stop_after_attempt, wait_exponential

from core.config import settings
from core.logger import log


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def chat_completion(
    system: str,
    user: str,
    model: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.3,
) -> str:
    """
    Call the configured LLM and return the assistant message as a string.
    Retries up to 3 times with exponential back-off on transient errors.
    """
    _model = model or settings.primary_model

    if settings.llm_provider == "anthropic":
        return _call_anthropic(system, user, _model, max_tokens, temperature)
    return _call_openai(system, user, _model, max_tokens, temperature)


def _call_openai(
    system: str,
    user: str,
    model: str,
    max_tokens: int,
    temperature: float,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    log.debug(f"[LLM] OpenAI call: model={model}, max_tokens={max_tokens}")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    content = response.choices[0].message.content or ""
    log.debug(f"[LLM] Response: {len(content)} chars")
    return content


def _call_anthropic(
    system: str,
    user: str,
    model: str,
    max_tokens: int,
    temperature: float,
) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    # Map OpenAI model names to Anthropic equivalents
    _model = "claude-opus-4-20250514" if "gpt-4" in model else "claude-haiku-4-5-20251001"
    log.debug(f"[LLM] Anthropic call: model={_model}, max_tokens={max_tokens}")

    message = client.messages.create(
        model=_model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    content = message.content[0].text if message.content else ""
    log.debug(f"[LLM] Response: {len(content)} chars")
    return content
