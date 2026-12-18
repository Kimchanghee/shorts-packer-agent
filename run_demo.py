#!/usr/bin/env python3
"""Run one task through ShortsPacker and print the script and the run's numbers.

    python run_demo.py --task t1 --mode v2

Needs a model. Either point LLM_BASE_URL at a real OpenAI-compatible endpoint,
or start the stub fixture first:

    python -m tests.stub_llm --policy noisy   # not a model; see tests/stub_llm.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from shorts_agent import OpenAICompatibleProvider, Settings, ShortsPacker
from shorts_agent import tracing

DATA = Path(__file__).resolve().parent / "data"


def load_task(task_id: str) -> dict:
    tasks = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))
    for task in tasks:
        if task["id"] == task_id:
            return task
    raise SystemExit(f"unknown task {task_id!r}; available: {[t['id'] for t in tasks]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="t1")
    parser.add_argument("--mode", default="v2", choices=["v1", "v2"])
    parser.add_argument("--conversation-id", default=None)
    parser.add_argument("--no-sentry", action="store_true", help="run without sending traces")
    args = parser.parse_args()

    if args.no_sentry:
        tracing.init_sentry(dsn="", sample_rate=0.0)
    else:
        tracing.init_sentry()

    settings = Settings.from_env(mode=args.mode)
    agent = ShortsPacker(OpenAICompatibleProvider(settings), settings, mode=args.mode)
    result = agent.run(load_task(args.task), conversation_id=args.conversation_id)
    tracing.flush()

    print(f"\n=== {result.task_id} / {args.mode} / {settings.model} ===")
    print(result.final_text or "(no final text)")
    print("\n--- run ---")
    print(json.dumps(result.metrics.to_dict(), indent=2, ensure_ascii=False))
    if result.events:
        print("--- harness events ---")
        for event in result.events:
            print(json.dumps(event, ensure_ascii=False))
    print(f"\ntrace id: {result.trace_id}")
    print("Sentry: Explore -> Traces, or Dashboards -> AI Agents -> Overview.")


if __name__ == "__main__":
    main()
