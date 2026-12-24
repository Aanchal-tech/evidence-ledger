"""Thin LLM client layer.

The extractor only needs one capability: send a conversation, get text back
(plus token counts, so cost can be reported later). Keeping it behind a tiny
protocol means the pipeline can run against:

- AnthropicClient   Anthropic API   (needs ANTHROPIC_API_KEY)
- AnthropicClient   Amazon Bedrock  (needs AWS credentials + a Bedrock model id)
- OpenAIClient      OpenAI API      (needs OPENAI_API_KEY + a model name)
- FakeLLMClient     canned answers  (offline runs and tests; no network)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .schemas import DocType

DEFAULT_MODEL = "claude-sonnet-5-5"


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    def complete(self, system: str, messages: list[dict]) -> LLMResponse: ...


class AnthropicClient:
    """Works with the Anthropic API or Amazon Bedrock (same Messages interface)."""

    def __init__(self, backend: str = "anthropic", model: str | None = None, max_tokens: int = 8192):
        import anthropic  # imported lazily so tests and offline runs need no SDK

        self.max_tokens = max_tokens
        if backend == "bedrock":
            self.model = model or os.environ.get("LOANUW_MODEL")
            if not self.model:
                raise SystemExit(
                    "Bedrock needs a Bedrock model id: pass --model or set LOANUW_MODEL "
                    "(for example an Anthropic model enabled in your AWS account)."
                )
            self._client = anthropic.AnthropicBedrock(aws_region=os.environ.get("AWS_REGION", "us-east-1"))
        elif backend == "anthropic":
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise SystemExit("Set ANTHROPIC_API_KEY to use the Anthropic API backend.")
            self.model = model or os.environ.get("LOANUW_MODEL") or DEFAULT_MODEL
            self._client = anthropic.Anthropic()
        else:
            raise ValueError(f"unknown backend {backend!r}")

    def complete(self, system: str, messages: list[dict]) -> LLMResponse:
        resp = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens, temperature=0,
            system=system, messages=messages,
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        return LLMResponse(text, resp.usage.input_tokens, resp.usage.output_tokens)


class OpenAIClient:
    """OpenAI Chat Completions. The model name is required: model names change often,
    so check OpenAI's model list and pass one with --model or $LOANUW_MODEL."""

    def __init__(self, model: str | None = None, max_tokens: int = 8192):
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("Set OPENAI_API_KEY to use the OpenAI backend.")
        self.model = model or os.environ.get("LOANUW_MODEL")
        if not self.model:
            raise SystemExit("The OpenAI backend needs a model name: pass --model or set LOANUW_MODEL.")
        try:
            import openai  # imported lazily so the other backends need no OpenAI SDK
        except ImportError:
            raise SystemExit("The OpenAI backend needs the SDK: pip install openai")
        self.max_tokens = max_tokens
        self._openai = openai
        self._client = openai.OpenAI()

    def complete(self, system: str, messages: list[dict]) -> LLMResponse:
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, *messages],
            max_completion_tokens=self.max_tokens,
            temperature=0,
            response_format={"type": "json_object"},  # JSON mode; the prompt already says "JSON"
        )
        # Some models reject temperature or JSON mode. Drop whichever one the API names and retry.
        for _ in range(3):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except self._openai.BadRequestError as exc:
                msg = str(exc).lower()
                dropped = [k for k in ("temperature", "response_format") if k in msg and k in kwargs]
                if not dropped:
                    raise
                for k in dropped:
                    kwargs.pop(k)
        else:
            raise RuntimeError("OpenAI request kept failing after dropping unsupported parameters")
        usage = resp.usage
        return LLMResponse(resp.choices[0].message.content or "",
                           usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0)


class FakeLLMClient:
    """Returns a canned JSON answer per document type. No network.

    It finds the document type from the 'DOCUMENT TYPE: <name>' line that the
    extractor always puts in the first user message. `responses` maps a
    document type to the raw text to return; pass a list to return a different
    string on each successive call (useful for testing retries).
    """

    def __init__(self, responses: dict[DocType, str | list[str]]):
        self.responses = {k: ([v] if isinstance(v, str) else list(v)) for k, v in responses.items()}
        self.calls: list[tuple[str, list[dict]]] = []

    @classmethod
    def from_ground_truth(cls, truth_file: Path) -> "FakeLLMClient":
        """A perfect 'model': answers with the ground-truth fields for the case."""
        facts = json.loads(Path(truth_file).read_text())["facts"]
        return cls({d: json.dumps(facts[d.value]) for d in DocType if facts.get(d.value)})

    def complete(self, system: str, messages: list[dict]) -> LLMResponse:
        self.calls.append((system, [dict(m) for m in messages]))
        first = messages[0]["content"]
        for doc in DocType:
            if f"DOCUMENT TYPE: {doc.value}" in first:
                queue = self.responses.get(doc)
                if not queue:
                    raise KeyError(f"FakeLLMClient has no response for {doc.value}")
                text = queue.pop(0) if len(queue) > 1 else queue[0]
                return LLMResponse(text, input_tokens=len(first) // 4, output_tokens=len(text) // 4)
        raise KeyError("no DOCUMENT TYPE line in the prompt")
