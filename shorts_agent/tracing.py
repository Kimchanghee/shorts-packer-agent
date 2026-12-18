"""Sentry Agent Tracing helpers (manual instrumentation, sentry-sdk 3.x).

The agent calls an OpenAI-compatible endpoint through a small hand-written HTTP
client (see providers.py), so there is no framework integration to lean on and
every span here is created by hand:

    invoke_agent ShortsPacker        gen_ai.invoke_agent
      |- chat <model>                gen_ai.chat
      |- execute_tool fetch_product  gen_ai.execute_tool
      |- chat <model>
      |- ...

Why manual spans and not the OpenAI integration: the harness must work against
any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio, OpenRouter, the real
API), and the SDK integration would create a second set of spans on top of the
ones we control. One span per model call, one per tool call, named the way the
Sentry docs ask for.
"""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import sentry_sdk

AGENT_NAME = "ShortsPacker"

# Span attributes are primitives only; long strings are cut so one huge tool
# result cannot bloat every span of the run.
MAX_ATTR_CHARS = 8000

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(api[_-]?key\"?\s*[:=]\s*)\"?[A-Za-z0-9._\-]{8,}"),
]


def scrub(text: str) -> str:
    """Redact credentials that a tool result or prompt could have picked up."""
    if not text:
        return text
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text


def _attr(value: Any) -> Any:
    if isinstance(value, str):
        value = scrub(value)
        if len(value) > MAX_ATTR_CHARS:
            return value[:MAX_ATTR_CHARS] + f"...[truncated {len(value) - MAX_ATTR_CHARS} chars]"
        return value
    return value


def before_send_span(span: dict, hint: dict) -> Optional[dict]:
    """Last line of defence before a span leaves the process."""
    attributes = span.get("attributes")
    if isinstance(attributes, dict):
        for key, entry in attributes.items():
            if isinstance(entry, dict) and isinstance(entry.get("value"), str):
                entry["value"] = _attr(entry["value"])
    return span


def init_sentry(
    dsn: Optional[str] = None,
    *,
    environment: Optional[str] = None,
    release: Optional[str] = None,
    sample_rate: float = 1.0,
    transport: Any = None,
) -> bool:
    """Initialise the SDK. Returns True when spans will actually be sent."""
    dsn = dsn if dsn is not None else os.environ.get("SENTRY_DSN", "")
    environment = environment or os.environ.get("SENTRY_ENVIRONMENT", "development")
    release = release or os.environ.get("SENTRY_RELEASE") or None

    options: dict[str, Any] = {
        "dsn": dsn or None,
        "traces_sample_rate": sample_rate,
        "environment": environment,
        "before_send_span": before_send_span,
    }
    if release:
        options["release"] = release
    if transport is not None:
        options["transport"] = transport

    # sentry-sdk 3.x records model input/output through data_collection and no
    # longer accepts send_default_pii at all; 2.x has no data_collection and uses
    # send_default_pii instead.
    try:
        sentry_sdk.init(
            **options,
            data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        )
    except TypeError:  # pragma: no cover - 2.x fallback
        sentry_sdk.init(**options, send_default_pii=True)
    return bool(dsn)


def set_conversation(conversation_id: str) -> None:
    """Groups every gen_ai span of a session under one Conversations entry."""
    sentry_sdk.ai.set_conversation_id(conversation_id)


def set_run_context(release: str, environment: str) -> None:
    """Tag every span of this run with its harness version and model name.

    ``sentry_sdk.init`` reads release and environment once per process, so a
    bench that runs both versions in one process would otherwise land in a
    single release and a single environment — and the before/after filter the
    post relies on would not exist. Isolation-scope attributes are merged into
    every span captured while that scope is active, including the HTTP spans
    the SDK creates underneath the chat span.
    """
    scope = sentry_sdk.get_isolation_scope()
    scope.set_attribute("sentry.release", release)
    scope.set_attribute("sentry.environment", environment)


def new_trace() -> None:
    """Start a fresh trace for the next agent run.

    Without this, a long-lived process keeps the propagation context of the
    previous run, every agent span becomes a second segment of the same trace,
    and Sentry counts one run instead of N. One run, one trace.
    """
    try:
        sentry_sdk.new_trace()
    except AttributeError:  # pragma: no cover - older 3.x builds
        from sentry_sdk.traces import new_trace as _new_trace

        _new_trace()


def gen_ai_messages(messages: list[dict]) -> str:
    """OpenAI-format messages -> the {role, parts} shape Sentry renders."""
    converted = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue  # goes into gen_ai.system_instructions instead
        parts = []
        if message.get("content"):
            parts.append({"type": "text", "content": message["content"]})
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {"_raw": function.get("arguments")}
            parts.append(
                {
                    "type": "tool_call",
                    "id": call.get("id"),
                    "name": function.get("name"),
                    "arguments": arguments,
                }
            )
        if role == "tool":
            parts = [
                {
                    "type": "tool_call_response",
                    "id": message.get("tool_call_id"),
                    "name": message.get("name"),
                    "content": message.get("content", ""),
                }
            ]
            role = "tool"
        if parts:
            converted.append({"role": role, "parts": parts})
    return json.dumps(converted, ensure_ascii=False)


def record_usage(span, usage: Optional[dict]) -> None:
    """Token totals, when the provider reported them."""
    if not usage:
        return
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if prompt is not None:
        span.set_attribute("gen_ai.usage.input_tokens", int(prompt))
    if completion is not None:
        span.set_attribute("gen_ai.usage.output_tokens", int(completion))
    if total is None and prompt is not None and completion is not None:
        total = int(prompt) + int(completion)
    if total is not None:
        span.set_attribute("gen_ai.usage.total_tokens", int(total))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached:
        span.set_attribute("gen_ai.usage.cache_read.input_tokens", int(cached))


@contextmanager
def agent_span(
    *,
    model: str,
    provider: str,
    input_messages: list[dict],
    system_instructions: str,
    tool_definitions: list[dict],
) -> Iterator[Any]:
    with sentry_sdk.start_span(
        name=f"invoke_agent {AGENT_NAME}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.provider.name": provider,
            "gen_ai.request.model": model,
            "gen_ai.system_instructions": _attr(system_instructions),
            "gen_ai.input.messages": _attr(gen_ai_messages(input_messages)),
            "gen_ai.tool.definitions": _attr(json.dumps(tool_definitions, ensure_ascii=False)),
        },
    ) as span:
        yield span


@contextmanager
def chat_span(
    *,
    model: str,
    provider: str,
    messages: list[dict],
    system_instructions: str,
    tool_definitions: list[dict],
    turn: int,
) -> Iterator[Any]:
    with sentry_sdk.start_span(
        name=f"chat {model}",
        attributes={
            "sentry.op": "gen_ai.chat",
            "gen_ai.operation.name": "chat",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.provider.name": provider,
            "gen_ai.request.model": model,
            "gen_ai.system_instructions": _attr(system_instructions),
            "gen_ai.input.messages": _attr(gen_ai_messages(messages)),
            "gen_ai.tool.definitions": _attr(json.dumps(tool_definitions, ensure_ascii=False)),
            "agent.turn": turn,
        },
    ) as span:
        yield span


@contextmanager
def tool_span(*, name: str, arguments: Any, call_id: str) -> Iterator[Any]:
    with sentry_sdk.start_span(
        name=f"execute_tool {name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.id": str(call_id),
            "gen_ai.tool.call.arguments": _attr(json.dumps(arguments, ensure_ascii=False)),
        },
    ) as span:
        yield span


def mark_error(span, error_type: str) -> None:
    span.status = "error"
    span.set_attribute("error.type", error_type)


def flush(timeout: float = 10.0) -> None:
    """Short CLI runs exit before the background transport drains; flush first."""
    sentry_sdk.flush(timeout=timeout)
