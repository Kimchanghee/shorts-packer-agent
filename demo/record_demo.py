#!/usr/bin/env python3
"""Record one real run of ShortsPacker as a line-by-line timeline.

    python demo/record_demo.py --task t1 --mode v1
    python demo/record_demo.py --task t1 --mode v1 --mode v2

It runs the same agent loop the benchmark runs, and prints what the harness
does at each step -- one line per model call (with that call's prompt tokens)
and one per tool call (with the size of the result it handed back). Every line
carries the second it happened at, and the whole timeline is written to
demo/capture-<task>-<mode>.jsonl so the demo video can be rendered from the
run's own timing instead of a made-up animation.

Nothing is simulated: the numbers printed here are the numbers of this run.
Tracing is off by default so a recording does not add runs to the Sentry
project the 30-run benchmark lives in; pass --sentry to send them anyway.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shorts_agent import OpenAICompatibleProvider, Settings, ShortsPacker  # noqa: E402
from shorts_agent import agent as agent_module  # noqa: E402
from shorts_agent import tracing  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def _short_tokens(count: int | None) -> str:
    if count is None:
        return "?"
    if count >= 1000:
        return f"{count / 1000:.1f}K"
    return str(count)


def _commas(count: int) -> str:
    return f"{count:,}"


class Recorder:
    """Collects (seconds since start, kind, text) and echoes to the terminal."""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.lines: list[dict] = []

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def add(self, kind: str, text: str, **extra) -> None:
        entry = {"t": round(self.elapsed, 2), "kind": kind, "text": text, **extra}
        self.lines.append(entry)
        print(f"[{entry['t']:>6.2f}s] {text}", flush=True)


def run_once(task: dict, mode: str, recorder: Recorder, send_sentry: bool) -> dict:
    if send_sentry:
        tracing.init_sentry()
    else:
        tracing.init_sentry(dsn="", sample_rate=0.0)

    settings = Settings.from_env(mode=mode)
    provider = OpenAICompatibleProvider(settings)
    original_chat = provider.chat
    turn = {"n": 0}

    def chat_with_log(messages, tools):
        turn["n"] += 1
        index = turn["n"]
        started = time.perf_counter()
        result = original_chat(messages, tools)
        took = time.perf_counter() - started
        prompt = (result.usage or {}).get("prompt_tokens")
        out = (result.usage or {}).get("completion_tokens")
        tool_names = ", ".join(call.name for call in result.tool_calls) or "(text answer)"
        recorder.add(
            "chat",
            f"turn {index}  chat {settings.model}  ->  {_short_tokens(prompt)} in / {out} out  ({took:.2f}s)  {tool_names}",
            turn=not None,
            prompt_tokens=prompt,
            output_tokens=out,
            seconds=round(took, 2),
            tools=[call.name for call in result.tool_calls],
        )
        return result

    provider.chat = chat_with_log  # type: ignore[method-assign]

    original_call_tool = agent_module.call_tool

    def call_tool_with_log(name, arguments, normalize=False):
        content, repaired = original_call_tool(name, arguments, normalize=normalize)
        shown = json.dumps(arguments, ensure_ascii=False)
        if len(shown) > 68:
            shown = shown[:65] + "..."
        note = "  [repaired]" if repaired else ""
        recorder.add(
            "tool",
            f"       {name}({shown})  ->  {_commas(len(content))} chars{note}",
            tool=name,
            chars=len(content),
            repaired=bool(repaired),
        )
        return content, repaired

    agent_module.call_tool = call_tool_with_log  # type: ignore[assignment]
    try:
        packer = ShortsPacker(provider, settings, mode=mode)
        run_task = {"id": task["id"], "product_id": task["product_id"], "platform": task["platform"],
                    "duration_s": task["duration_s"], "tone": task.get("tone"), "goal": task.get("goal")}
        result = packer.run(run_task)
        tracing.flush()
    finally:
        agent_module.call_tool = original_call_tool  # type: ignore[assignment]

    metrics = result.metrics
    recorder.add("final", result.final_text or "(no final text)")
    recorder.add(
        "summary",
        f"{metrics.turns} model calls · {metrics.tool_calls} tool calls · "
        f"{_commas(metrics.input_tokens or 0)} input tokens · "
        f"{metrics.tool_result_chars:,} tool-result chars · {metrics.latency_ms / 1000:.1f}s",
    )
    return {
        "task_id": result.task_id,
        "mode": mode,
        "release": metrics.release,
        "model": settings.model,
        "metrics": metrics.to_dict(),
        "trace_id": result.trace_id,
        "final_text": result.final_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="t1")
    parser.add_argument("--mode", action="append", choices=["v1", "v2"], default=None)
    parser.add_argument("--sentry", action="store_true", help="send this recording's traces to Sentry")
    args = parser.parse_args()

    modes = args.mode or ["v1"]
    tasks = json.loads((ROOT / "data" / "tasks.json").read_text(encoding="utf-8"))
    task = next(t for t in tasks if t["id"] == args.task)

    for mode in modes:
        recorder = Recorder()
        settings = Settings.from_env(mode=mode)
        release = f"shorts-packer@{'0.1.0' if mode == 'v1' else '0.2.0'}"
        recorder.add("cmd", f"$ python demo/record_demo.py --task {args.task} --mode {mode}")
        recorder.add("head", f"ShortsPacker · {args.task} · {mode} · {release} · {settings.model}")
        produced = run_once(task, mode, recorder, args.sentry)
        path = OUT_DIR / f"capture-{args.task}-{mode}.jsonl"
        payload = {
            "command": f"python demo/record_demo.py --task {args.task} --mode {mode}",
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "sentry": bool(args.sentry),
            "run": produced,
            "lines": recorder.lines,
            "duration_s": recorder.elapsed,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwrote {path.relative_to(ROOT)} ({len(recorder.lines)} lines, {recorder.elapsed:.1f}s)\n")


if __name__ == "__main__":
    main()
