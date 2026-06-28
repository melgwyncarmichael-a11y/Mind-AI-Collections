"""
Provider-agnostic LLM client.

All call sites use complete(model, system, user, max_tokens) -> str and never
touch a provider SDK directly. Switching between DeepSeek and Anthropic is a single
env var (LLM_PROVIDER) — see config/agent_config.py.

DeepSeek uses the OpenAI-compatible API: the OpenAI SDK pointed at
https://api.deepseek.com. The system prompt is folded into the messages array as a
system-role message (DeepSeek supports this), whereas Anthropic takes it as a
separate `system=` parameter — complete() hides that difference.

The provider client is created lazily on first call. This keeps `import` cheap and,
crucially, lets the non-LLM parts of the pipeline (scoring, reporting) run even when
no API key is set — the credential error only surfaces if you actually call the LLM.
"""

import os

from dotenv import load_dotenv

from config.agent_config import LLM_PROVIDER

load_dotenv()

_client = None


def _get_client():
    global _client
    if _client is not None:
        return _client

    if LLM_PROVIDER == 'deepseek':
        import openai
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Add it to .env or export it before "
                "running any step that calls the LLM (extraction, rationale, transcript "
                "generation). Non-LLM steps do not need it."
            )
        _client = openai.OpenAI(base_url="https://api.deepseek.com", api_key=api_key)

    elif LLM_PROVIDER == 'anthropic':
        import anthropic
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to .env or export it before "
                "running any step that calls the LLM."
            )
        _client = anthropic.Anthropic()

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER={LLM_PROVIDER!r}. Expected 'deepseek' or 'anthropic'."
        )

    return _client


def complete(model: str, system: str, user: str, max_tokens: int) -> str:
    """Single-turn completion. Returns the assistant's text content."""
    client = _get_client()

    if LLM_PROVIDER == 'deepseek':
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user},
            ],
        )
        return response.choices[0].message.content

    # anthropic
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{'role': 'user', 'content': user}],
    )
    return response.content[0].text
