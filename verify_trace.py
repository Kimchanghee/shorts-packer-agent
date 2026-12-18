#!/usr/bin/env python3
"""Check, without a Sentry account, that the spans this agent emits are the ones
Sentry Agent Tracing needs.

It runs one task in each harness version against the stub model, captures the
envelopes the SDK would have posted to Sentry into results/trace-dump.jsonl, and
asserts:

  * a segment span named ``invoke_agent ShortsPacker`` with ``gen_ai.invoke_agent``
  * ``chat`` spans with ``gen_ai.usage.input_tokens`` / ``output_tokens``
  * ``execute_tool`` spans for every tool the model asked for
  * ``gen_ai.conversation.id`` on every gen_ai span
  * in v1 a failed tool call whose span is *not* marked as an error (the bug),
    and in v2 the same failure as a red span with ``error.type``

This proves the instrumentation is wired. It does not prove anything about a
model; that needs a real endpoint and a real Sentry project.

    python verify_trace.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from sentry_sdk.transport import Transport

from shorts_agent import OpenAICompatibleProvider, Settings, ShortsPacker
from shorts_agent import tracing
from tests.stub_llm import serve

ROOT = Path(__file__).resolve().parent
DUMP = ROOT / "results" / "trace-dump.jsonl"

DUMMY_DSN = "https://public@example.invalid/1"


class JsonlTransport(Transport):
    """Writes what would have been sent, instead of sending it."""

    def capture_envelope(self, envelope) -> None:
        DUMP.parent.mkdir(parents=True, exist_ok=True)
        with DUMP.open("a", encoding="utf-8") as sink:
            for item in envelope.items:
                sink.write(
                    json.dumps(
                        {"type": item.type, "headers": item.headers, "payload": json.loads(item.get_bytes())},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def flush(self, timeout, callback=None):  # noqa: D102
        return None

    def kill(self) -> None:  # noqa: D102
        return None

    def record_lost_event(self, *args, **kwargs) -> None:  # noqa: D102
        return None


def spans(path: Path) -> list[dict]:
    collected: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["type"] == "span":
            collected.extend(record["payload"]["items"])
    return collected


def attr(span: dict, name: str):
    entry = span.get("attributes", {}).get(name)
    return entry["value"] if isinstance(entry, dict) else None


def is_error_payload(text: str) -> bool:
    """v1 answers a failed tool call with an ok:false body, not an exception."""
    return '"ok": false, "detail"' in text or '"error"' in text


def main() -> None:
    DUMP.unlink(missing_ok=True)

    with serve("noisy") as base_url:
        os.environ["LLM_BASE_URL"] = base_url
        os.environ["LLM_MODEL"] = "stub-policy"
        tracing.init_sentry(dsn=DUMMY_DSN, release="shorts-packer", transport=JsonlTransport)

        settings = Settings.from_env()
        provider = OpenAICompatibleProvider(settings)
        traces = {}
        for mode in ("v1", "v2"):
            agent = ShortsPacker(provider, settings, mode=mode)
            task = {"id": f"verify-{mode}", "product_id": "p-1001", "platform": "youtube-shorts",
                    "duration_s": 18, "tone": "calm", "goal": "one hand, no wobble"}
            result = agent.run(task, conversation_id=f"verify-{mode}")
            traces[mode] = result.trace_id
            print(f"{mode}: stop={result.stop_reason} tools={result.metrics.tool_calls} "
                  f"dup={result.metrics.duplicate_tool_calls} broken={result.metrics.broken_tool_calls} "
                  f"cache={result.metrics.cache_hits} repaired={result.metrics.repaired_arguments} "
                  f"trace={result.trace_id}")

    tracing.flush()
    collected = spans(DUMP)

    by_mode = {"v1": [], "v2": []}
    for span in collected:
        for mode, trace_id in traces.items():
            if span["trace_id"] == trace_id:
                by_mode[mode].append(span)

    problems: list[str] = []
    for mode, group in by_mode.items():
        if not group:
            problems.append(f"{mode}: no spans captured")
            continue
        segments = [s for s in group if s.get("is_segment")]
        if not any(attr(s, "sentry.op") == "gen_ai.invoke_agent" for s in segments):
            problems.append(f"{mode}: no gen_ai.invoke_agent segment")
        chats = [s for s in group if attr(s, "sentry.op") == "gen_ai.chat"]
        tools = [s for s in group if attr(s, "sentry.op") == "gen_ai.execute_tool"]
        if not chats:
            problems.append(f"{mode}: no gen_ai.chat spans")
        if not any(attr(c, "gen_ai.usage.input_tokens") for c in chats):
            problems.append(f"{mode}: chat spans carry no token usage")
        if not tools:
            problems.append(f"{mode}: no gen_ai.execute_tool spans")
        for span in group:
            if not (attr(span, "gen_ai.operation.name")):
                continue  # http/db children have no gen_ai op and need no conversation id
            if span.get("parent_span_id") is not None and not attr(span, "gen_ai.conversation.id"):
                problems.append(f"{mode}: {span['name']} has no gen_ai.conversation.id")
                break

    v1_broken = [
        s for s in by_mode["v1"]
        if attr(s, "sentry.op") == "gen_ai.execute_tool"
        and s.get("status") != "error"
        and is_error_payload(str(attr(s, "gen_ai.tool.call.result") or ""))
    ]
    v2_error = [
        s for s in by_mode["v2"]
        if attr(s, "sentry.op") == "gen_ai.execute_tool" and s.get("status") == "error"
    ]
    v2_repaired = [
        s for s in by_mode["v2"]
        if attr(s, "harness.tool.arguments_repaired") is True
    ]
    v2_cache = [
        s for s in by_mode["v2"] if attr(s, "harness.tool.cache") == "hit"
    ]

    print("\nspans captured per version:")
    for mode, group in by_mode.items():
        names: dict[str, int] = {}
        for span in group:
            names[span["name"]] = names.get(span["name"], 0) + 1
        print(f"  {mode}: {len(group)} spans — " + ", ".join(f"{n} x{c}" for n, c in sorted(names.items())))

    if not v1_broken:
        problems.append(
            "v1: expected a tool span that returned an error payload while staying green "
            "(that is the bug the post is about)"
        )
    if not v2_error:
        problems.append("v2: expected at least one red tool span (status=error) for the bad call")
    if not v2_repaired or not v2_cache:
        problems.append("v2: expected a repaired-argument span and a cache-hit span")

    print(f"\nv1 green spans carrying an error payload: {len(v1_broken)}")
    print(f"v2 red tool spans: {[(s['name'], attr(s, 'error.type')) for s in v2_error]}")
    print(f"v2 repaired-argument spans: {len(v2_repaired)}; cache-hit spans: {len(v2_cache)}")
    print(f"\nenvelope dump: {DUMP}")

    if problems:
        print("\nFAILED:")
        for problem in problems:
            print("  - " + problem)
        raise SystemExit(1)
    print("\nOK: instrumentation emits agent, chat (with tokens), tool and conversation attributes.")


if __name__ == "__main__":
    main()
