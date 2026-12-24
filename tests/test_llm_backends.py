"""OpenAI backend: tested with a stub SDK object, so no network and no openai package needed."""
import sys
import types

import pytest

from loanuw.llm import OpenAIClient


class FakeBadRequest(Exception):
    pass


def make_client(monkeypatch, behaviours):
    """behaviours: list of exceptions/values returned by successive create() calls."""
    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            b = behaviours.pop(0)
            if isinstance(b, Exception):
                raise b
            return b

    stub = types.SimpleNamespace(
        BadRequestError=FakeBadRequest,
        OpenAI=lambda: types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions())),
    )
    monkeypatch.setitem(sys.modules, "openai", stub)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    return OpenAIClient("some-model"), calls


def reply(text="{}"):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))],
        usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def test_system_prompt_is_prepended_and_usage_is_read(monkeypatch):
    client, calls = make_client(monkeypatch, [reply('{"a": 1}')])
    out = client.complete("SYS", [{"role": "user", "content": "hi"}])
    assert out.text == '{"a": 1}' and (out.input_tokens, out.output_tokens) == (10, 5)
    assert calls[0]["messages"][0] == {"role": "system", "content": "SYS"}
    assert calls[0]["messages"][1]["content"] == "hi" and calls[0]["model"] == "some-model"


def test_unsupported_temperature_is_dropped_and_retried(monkeypatch):
    client, calls = make_client(monkeypatch, [FakeBadRequest("Unsupported value: 'temperature' does not support 0"), reply()])
    client.complete("S", [{"role": "user", "content": "x"}])
    assert "temperature" in calls[0] and "temperature" not in calls[1] and "response_format" in calls[1]


def test_unrelated_bad_request_is_not_swallowed(monkeypatch):
    client, _ = make_client(monkeypatch, [FakeBadRequest("context length exceeded")])
    with pytest.raises(FakeBadRequest):
        client.complete("S", [{"role": "user", "content": "x"}])


def test_requires_key_and_model(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        OpenAIClient("m")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.delenv("LOANUW_MODEL", raising=False)
    with pytest.raises(SystemExit):
        OpenAIClient(None)
