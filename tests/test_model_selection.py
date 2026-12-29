"""The model comes with each request (no network)."""

import pytest
from pydantic import ValidationError

import app.llm.models as models
import app.summarize.service as summarize_module
from app.summarize.pipeline import SummaryResult
from app.summarize.schemas import SummarizeRequest


def test_summary_uses_the_requested_model(monkeypatch):
    calls = []

    def fake(provider, model, text, language):
        calls.append((provider, model, language))
        return SummaryResult("short", "single", len(text), len(text))

    monkeypatch.setattr(summarize_module, "generate_summary", fake)
    service = summarize_module.SummarizeService()

    assert service.summarize("text", "openai", "gpt-4o-mini", "en")["model_name"] == "openai/gpt-4o-mini"
    assert service.summarize("text", "ollama", "qwen2.5:3b", "vi")["model_name"] == "qwen2.5:3b"
    assert calls == [("openai", "gpt-4o-mini", "en"), ("ollama", "qwen2.5:3b", "vi")]


def test_request_needs_a_known_provider_and_a_model():
    with pytest.raises(ValidationError):
        SummarizeRequest(text="t", provider="other", model_name="m")
    with pytest.raises(ValidationError):
        SummarizeRequest(text="t", provider="openai")


def test_check_reports_an_unreachable_provider(monkeypatch):
    def down(model):
        raise ConnectionError("refused")

    monkeypatch.setattr(models, "check_ollama_model", down)
    assert "refused" in models.check_model("ollama", "qwen2.5:3b")
