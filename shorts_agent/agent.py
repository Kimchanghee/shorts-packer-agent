"""The agent loop: ask the model, run what it asks for, repeat, stop.

Two harness versions share this loop. The difference is not in the prompt — it
is in what the harness does around each tool call:

  v1  tool results are passed through whole, nothing is cached, nothing is
      validated, and a failed tool call is reported back to the model as a
      short "it failed" string with the span left green.
  v2  tool results are projected to what the writer needs, an identical call is
      served from cache with its own span, ``"18s"`` is repaired to ``18``
      before the call, a second failed call for the same tool ends the retry
      loop, and every failure is a red span with an ``error.type``.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from . import tracing
from .config import Settings
from .metrics import RunMetrics
from .providers import ChatResult, OpenAICompatibleProvider
from .tools import ToolError, call_tool, tool_definitions

SYSTEM_PROMPT = """You are ShortsPacker, an assistant that writes scripts for 15-22 second vertical product videos.

Work in this order:
1. fetch_product for the product in the brief.
2. get_review_sample for the same product, to find one objection worth answering.
3. timing_plan for the requested duration.
4. Write the script, then call check_claims with the draft.
5. If check_claims reports a banned claim, rewrite the line and call it again.

Write the final script in exactly this shape, in English, no markdown headings:
HOOK (0-2s): one line
BODY: two or three lines, each one sentence
CTA (last 2s): one line
ON-SCREEN: the caption text, under 60 characters

Rules: do not invent specifications that are not in the listing, do not use banned claims, keep to the word budget from timing_plan, and never mention the price unless the brief asks for it."""

MODE_LIMITS = {
    "v1": {"max_turns": 12, "normalize": False, "cache": False, "budget": 0},
    "v2": {"max_turns": 10, "normalize": True, "cache": True, "budget": 2},
}


@dataclass
class RunResult:
    task_id: str
    final_text: str
    stop_reason: str
    trace_id: str
    metrics: RunMetrics
    events: list[dict] = field(default_factory=list)


def _canonical(arguments: dict) -> str:
    return json.dumps(arguments, sort_keys=True, ensure_ascii=False)


def _assistant_message(result: ChatResult) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": result.content or None}
    if result.tool_calls:
        message["tool_calls"] = []
        for call in result.tool_calls:
            entry: dict[str, Any] = {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments_raw},
            }
            # Gemini 3.x via its OpenAI-compatible endpoint requires the thought
            # signature it returned to be echoed back on the next turn.
            if call.extra_content:
                entry["extra_content"] = call.extra_content
            message["tool_calls"].append(entry)
    return message


class ShortsPacker:
    def __init__(
        self,
        provider: OpenAICompatibleProvider,
        settings: Settings,
        mode: str = "v2",
        release: str = "shorts-packer",
    ) -> None:
        if mode not in MODE_LIMITS:
            raise ValueError(f"mode must be one of {sorted(MODE_LIMITS)}")
        self.provider = provider
        self.settings = settings
        self.mode = mode
        self.release = f"{release}@{ {'v1': '0.1.0', 'v2': '0.2.0'}[mode] }"
        self.limits = MODE_LIMITS[mode]

    def _task_prompt(self, task: dict) -> str:
        return (
            f"Product id: {task['product_id']}\n"
            f"Platform: {task['platform']}\n"
            f"Duration: {task['duration_s']} seconds\n"
            f"Tone: {task.get('tone', 'neutral')}\n"
            f"What the video has to show: {task.get('goal', '')}"
        )

    def run(self, task: dict, conversation_id: Optional[str] = None) -> RunResult:
        started = time.perf_counter()
        conversation_id = conversation_id or f"short-{task['id']}-{uuid.uuid4().hex[:8]}"
        tracing.new_trace()
        tracing.set_conversation(conversation_id)
        tracing.set_run_context(self.release, self.settings.model)

        definitions = tool_definitions()
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._task_prompt(task)},
        ]
        metrics = RunMetrics(
            task_id=task["id"],
            mode=self.mode,
            model=self.settings.model,
            provider=self.settings.provider_name,
            release=self.release,
            environment=self.settings.model,
            conversation_id=conversation_id,
        )
        events: list[dict] = []
        cache: dict[str, str] = {}
        seen: set[str] = set()
        failures: dict[str, int] = {}
        final_text = ""
        stop_reason = "max_turns"
        trace_id = ""

        with tracing.agent_span(
            model=self.settings.model,
            provider=self.settings.provider_name,
            input_messages=messages,
            system_instructions=SYSTEM_PROMPT,
            tool_definitions=definitions,
        ) as root:
            # 3.x hands back a hex string here; 2.x handed back an int.
            raw_trace = root.trace_id
            trace_id = raw_trace if isinstance(raw_trace, str) else format(raw_trace, "032x")

            for turn in range(1, self.limits["max_turns"] + 1):
                with tracing.chat_span(
                    model=self.settings.model,
                    provider=self.settings.provider_name,
                    messages=messages,
                    system_instructions=SYSTEM_PROMPT,
                    tool_definitions=definitions,
                    turn=turn,
                ) as chat_span:
                    result = self.provider.chat(messages, definitions)
                    metrics.turns += 1
                    tracing.record_usage(chat_span, result.usage)
                    if result.usage:
                        prompt = result.usage.get("prompt_tokens")
                        completion = result.usage.get("completion_tokens")
                        metrics.input_tokens = (metrics.input_tokens or 0) + (prompt or 0)
                        metrics.output_tokens = (metrics.output_tokens or 0) + (completion or 0)
                    chat_span.set_attribute("gen_ai.response.model", result.model)
                    if result.response_id:
                        chat_span.set_attribute("gen_ai.response.id", result.response_id)
                    chat_span.set_attribute(
                        "gen_ai.response.finish_reasons", json.dumps([result.finish_reason])
                    )
                    chat_span.set_attribute(
                        "gen_ai.output.messages",
                        json.dumps(
                            [
                                {
                                    "role": "assistant",
                                    "parts": (
                                        [
                                            {
                                                "type": "tool_call",
                                                "id": call.id,
                                                "name": call.name,
                                                "arguments": call.arguments,
                                            }
                                            for call in result.tool_calls
                                        ]
                                        if result.tool_calls
                                        else [{"type": "text", "content": result.content}]
                                    ),
                                }
                            ],
                            ensure_ascii=False,
                        ),
                    )

                messages.append(_assistant_message(result))

                if not result.tool_calls:
                    final_text = result.content
                    stop_reason = "final"
                    break

                for call in result.tool_calls:
                    key = _canonical({"name": call.name, "args": call.arguments})
                    is_duplicate = key in seen
                    seen.add(key)
                    metrics.tool_calls += 1
                    if is_duplicate:
                        metrics.duplicate_tool_calls += 1

                    with tracing.tool_span(
                        name=call.name, arguments=call.arguments, call_id=call.id
                    ) as span:
                        if self.limits["cache"] and is_duplicate and key in cache:
                            content = cache[key]
                            metrics.cache_hits += 1
                            span.set_attribute("harness.tool.cache", "hit")
                            span.set_attribute("gen_ai.tool.call.result", content)
                            events.append(
                                {"turn": turn, "tool": call.name, "event": "cache_hit", "args": call.arguments}
                            )
                        elif self.limits["budget"] and failures.get(call.name, 0) >= self.limits["budget"]:
                            content = json.dumps(
                                {
                                    "error": {
                                        "type": "tool_budget_exceeded",
                                        "message": f"{call.name} already failed "
                                        f"{self.limits['budget']} times in this run",
                                        "retryable": False,
                                    }
                                }
                            )
                            metrics.broken_tool_calls += 1
                            tracing.mark_error(span, "tool_budget_exceeded")
                            span.set_attribute("gen_ai.tool.call.result", content)
                            events.append(
                                {"turn": turn, "tool": call.name, "event": "budget_stop", "args": call.arguments}
                            )
                        else:
                            try:
                                content, repaired = call_tool(
                                    call.name, dict(call.arguments), normalize=self.limits["normalize"]
                                )
                            except ToolError as error:
                                metrics.broken_tool_calls += 1
                                failures[call.name] = failures.get(call.name, 0) + 1
                                events.append(
                                    {
                                        "turn": turn,
                                        "tool": call.name,
                                        "event": "tool_error",
                                        "error_type": error.error_type,
                                        "args": call.arguments,
                                    }
                                )
                                if self.limits["normalize"]:
                                    tracing.mark_error(span, error.error_type)
                                    content = json.dumps(
                                        {
                                            "error": {
                                                "type": error.error_type,
                                                "message": error.message,
                                                "retryable": False,
                                                "hint": "fix the arguments and call again"
                                                if error.error_type.startswith("argument")
                                                else "do not call this tool again with the same arguments",
                                            }
                                        }
                                    )
                                else:
                                    # v1: a failed tool call looks like a successful, empty one.
                                    content = json.dumps({"ok": False, "detail": str(error)})
                                span.set_attribute("gen_ai.tool.call.result", content)
                            except TypeError as error:
                                # wrong keyword names reach the handler itself in v1
                                metrics.broken_tool_calls += 1
                                failures[call.name] = failures.get(call.name, 0) + 1
                                content = json.dumps({"ok": False, "detail": str(error)})
                                span.set_attribute("gen_ai.tool.call.result", content)
                                events.append(
                                    {
                                        "turn": turn,
                                        "tool": call.name,
                                        "event": "tool_typeerror",
                                        "detail": str(error),
                                    }
                                )
                            else:
                                if repaired:
                                    metrics.repaired_arguments += 1
                                    span.set_attribute("harness.tool.arguments_repaired", True)
                                    events.append(
                                        {"turn": turn, "tool": call.name, "event": "argument_repaired", "args": call.arguments}
                                    )
                                cache[key] = content
                                span.set_attribute("gen_ai.tool.call.result", content)

                        metrics.tool_result_chars += len(content)
                        metrics.largest_tool_result_chars = max(
                            metrics.largest_tool_result_chars, len(content)
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.id,
                                "name": call.name,
                                "content": content,
                            }
                        )

            metrics.latency_ms = round((time.perf_counter() - started) * 1000, 1)
            metrics.final_chars = len(final_text)
            metrics.stop_reason = stop_reason
            metrics.trace_id = trace_id
            total_input = metrics.input_tokens or 0
            total_output = metrics.output_tokens or 0
            metrics.total_tokens = total_input + total_output if (total_input or total_output) else None

            root.set_attribute(
                "gen_ai.output.messages",
                json.dumps(
                    [{"role": "assistant", "parts": [{"type": "text", "content": final_text}]}],
                    ensure_ascii=False,
                ),
            )
            root.set_attribute("harness.turns", metrics.turns)
            root.set_attribute("harness.tool_calls", metrics.tool_calls)
            root.set_attribute("harness.duplicate_tool_calls", metrics.duplicate_tool_calls)
            root.set_attribute("harness.broken_tool_calls", metrics.broken_tool_calls)
            root.set_attribute("harness.stop_reason", stop_reason)
            if metrics.input_tokens is not None:
                root.set_attribute("gen_ai.usage.input_tokens", metrics.input_tokens)
            if metrics.output_tokens is not None:
                root.set_attribute("gen_ai.usage.output_tokens", metrics.output_tokens)
            if metrics.total_tokens is not None:
                root.set_attribute("gen_ai.usage.total_tokens", metrics.total_tokens)

        return RunResult(
            task_id=task["id"],
            final_text=final_text,
            stop_reason=stop_reason,
            trace_id=trace_id,
            metrics=metrics,
            events=events,
        )
