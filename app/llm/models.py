"""Helpers about models themselves: display label and availability check."""

import logging

from app.llm.constants import (
    LLM_PROVIDER_OLLAMA,
    LLM_PROVIDER_OPENAI,
    MODEL_CHECK_TIMEOUT,
)

logger = logging.getLogger(__name__)


def model_label(provider: str, model: str) -> str:
    """Name stored with summaries and answers, e.g. "openai/gpt-4o-mini"."""
    return model if provider == LLM_PROVIDER_OLLAMA else f"{provider}/{model}"


def normalize_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def check_model(provider: str, model: str) -> str | None:
    """Return why the model cannot be used, or None when it is available."""
    try:
        if provider == LLM_PROVIDER_OPENAI:
            return check_openai_model(model)
        return check_ollama_model(model)
    except Exception as e:
        logger.warning("Cannot verify %s model %s: %s", provider, model, e)
        return f"cannot reach {provider}: {e}"


def check_ollama_model(model: str) -> str | None:
    import ollama

    from app.core.config import OLLAMA_HOST

    client = ollama.Client(host=OLLAMA_HOST, timeout=MODEL_CHECK_TIMEOUT)
    pulled = sorted(normalize_tag(m.model) for m in client.list().models if m.model)
    if normalize_tag(model) in pulled:
        return None
    return f"not pulled in Ollama (available: {', '.join(pulled) or 'none'})"


def check_openai_model(model: str) -> str | None:
    from openai import NotFoundError

    from app.core.config import OPENAI_API_KEY
    from app.llm.openai_client import OpenAIClient

    if not OPENAI_API_KEY:
        return "OPENAI_API_KEY is not set"
    client = OpenAIClient().client.with_options(timeout=MODEL_CHECK_TIMEOUT, max_retries=0)
    try:
        client.models.retrieve(model)
    except NotFoundError:
        return "not found, or not available to this OpenAI API key"
    return None
