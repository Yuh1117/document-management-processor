"""Token usage of a summary covers every model call (no network)."""

from types import SimpleNamespace as NS

import app.summarize.pipeline as pipeline
from app.llm.base import Completion, Usage
from app.llm.ollama_client import OllamaClient
from app.llm.openai_client import OpenAIClient


class CountingClient:
    def __init__(self, max_input_chars, reply="part"):
        self.max_input_chars = max_input_chars
        self.reply = reply
        self.calls = 0

    def generate(self, model, prompt, temperature=None):
        self.calls += 1
        return Completion(self.reply, Usage(100, 10, 40, 1))


def summarize(monkeypatch, client, text):
    monkeypatch.setattr(pipeline, "get_client", lambda provider: client)
    return pipeline.generate_summary("openai", "m", text, "en")


def test_single_call(monkeypatch):
    result = summarize(monkeypatch, CountingClient(10_000), "A short document.")
    assert result.usage == Usage(100, 10, 40, 1)


def test_long_document_adds_up_all_calls(monkeypatch):
    client = CountingClient(3000)
    text = " ".join(f"word{i}" for i in range(3000))
    result = summarize(monkeypatch, client, text)
    assert result.strategy == "map_reduce" and client.calls > 2
    n = client.calls
    assert result.usage == Usage(100 * n, 10 * n, 40 * n, n)


def test_repeated_reduce_adds_up_all_calls(monkeypatch):
    client = CountingClient(3000, reply=" ".join(f"r{i}" for i in range(250)))
    text = " ".join(f"word{i}" for i in range(3000))
    result = summarize(monkeypatch, client, text)
    assert result.usage.llm_calls == client.calls
    assert result.usage.input_tokens == 100 * client.calls


def test_openai_usage():
    client = OpenAIClient.__new__(OpenAIClient)
    usage = NS(prompt_tokens=50, completion_tokens=7, prompt_tokens_details=NS(cached_tokens=20))
    response = NS(choices=[NS(message=NS(content="hi"))], usage=usage)
    client.request = lambda *a, **k: response
    assert client.generate("m", "p") == Completion("hi", Usage(50, 7, 20, 1))
    response.usage = None
    assert client.generate("m", "p") == Completion("hi", Usage(llm_calls=1))


def test_ollama_usage():
    client = OllamaClient.__new__(OllamaClient)
    parts = [
        NS(response="he", done=False),
        NS(response="llo", done=False),
        NS(response="", done=True, prompt_eval_count=30, eval_count=5),
    ]
    client.client = NS(generate=lambda **k: iter(parts))
    assert client.generate("m", "p") == Completion("hello", Usage(30, 5, 0, 1))
    assert "".join(client.stream("m", "p")) == "hello"
