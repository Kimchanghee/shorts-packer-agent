"""A tiny OpenAI-compatible chat client.

Only ``POST {base_url}/chat/completions`` with tools is needed, so this uses the
standard library instead of pulling in an SDK. That keeps the harness runnable
against Ollama, vLLM, LM Studio, OpenRouter or api.openai.com with one env var,
and it keeps the Sentry spans unambiguous: every span in the trace was created
by this harness, not by an integration.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

from .config import Settings


class ProviderError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments_raw: str
    arguments: dict = field(default_factory=dict)
    extra_content: Optional[dict] = None


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ToolCall]
    usage: Optional[dict]
    model: str
    finish_reason: str
    response_id: str
    latency_ms: float


class OpenAICompatibleProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.url = f"{settings.base_url}/chat/completions"

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatResult:
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            # Azure OpenAI's gpt-5.x deployments accept max_completion_tokens
            # instead of max_tokens; everything else keeps the OpenAI field.
            os.environ.get("LLM_MAX_TOKENS_FIELD", "max_tokens"): self.settings.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.settings.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:  # 4xx from a bad model name, etc.
            detail = error.read().decode("utf-8", "replace")[:500]
            raise ProviderError(f"HTTP {error.code} from {self.url}: {detail}") from error
        except urllib.error.URLError as error:
            raise ProviderError(f"cannot reach {self.url}: {error.reason}") from error
        latency_ms = (time.perf_counter() - started) * 1000

        choices = body.get("choices") or []
        if not choices:
            raise ProviderError(f"no choices in response: {json.dumps(body)[:300]}")
        message = choices[0].get("message") or {}
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            raw = function.get("arguments") or "{}"
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {}
            calls.append(
                ToolCall(
                    id=call.get("id") or f"call_{int(time.time() * 1000)}",
                    name=function.get("name") or "",
                    arguments_raw=raw,
                    arguments=parsed if isinstance(parsed, dict) else {},
                    extra_content=call.get("extra_content"),
                )
            )

        return ChatResult(
            content=(message.get("content") or "").strip(),
            tool_calls=calls,
            usage=body.get("usage"),
            model=body.get("model") or self.settings.model,
            finish_reason=choices[0].get("finish_reason") or "stop",
            response_id=body.get("id") or "",
            latency_ms=latency_ms,
        )
