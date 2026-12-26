"""Optional LLM client wrapper with explicit deterministic fallback."""

from __future__ import annotations

from typing import Optional
import config


def get_reasoning_mode(use_llm: bool = True) -> str:
    """Return explicit mode tag distinguishing LLM-assisted vs deterministic reasoning."""
    if use_llm and config.is_llm_configured():
        return "llm_assisted"
    return "deterministic_rule_based"


def call_optional_llm(
    system_prompt: str,
    user_prompt: str,
    use_llm: bool = True,
    temperature: Optional[float] = None,
) -> Optional[str]:
    """Call configured OpenAI-compatible LLM if enabled & API key present; otherwise return None.

    Never claims deterministic output is LLM output.
    """
    if not (use_llm and config.is_llm_configured()):
        return None

    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL or None,
        )
        temp = config.LLM_TEMPERATURE if temperature is None else float(temperature)
        resp = client.chat.completions.create(
            model=config.LLM_MODEL,
            temperature=temp,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            timeout=25.0,
        )
        content = resp.choices[0].message.content
        return content.strip() if content else None
    except Exception:
        # Clean fallback to deterministic processing if API fails
        return None
