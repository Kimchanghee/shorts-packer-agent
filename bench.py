#!/usr/bin/env python3
"""Run every task through both harness versions and write the before/after table.

    export SENTRY_DSN=https://...        # required, or pass --no-sentry
    python bench.py --tasks all --modes v1,v2 --repeats 3

Output:
    results/runs.jsonl     one record per run (the raw evidence)
    results/summary.md     the table for the post, computed from those records

Ordering: repeats are the outer loop, so v1 and v2 see the same task in the same
repeat, back to back. Different repeats are still different samples — say so in
the post.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from shorts_agent import OpenAICompatibleProvider, Settings, ShortsPacker
from shorts_agent import tracing
from shorts_agent.metrics import RunMetrics
from shorts_agent.report import cost_per_run, load_prices, markdown_summary

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def load_tasks(selection: str) -> list[dict]:
    tasks = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))
    if selection in ("all", ""):
        return tasks
    wanted = {t.strip() for t in selection.split(",")}
    chosen = [t for t in tasks if t["id"] in wanted]
    if not chosen:
        raise SystemExit(f"no tasks matched {selection!r}")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="all")
    parser.add_argument("--modes", default="v1,v2")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="results")
    parser.add_argument("--release", default="shorts-packer")
    parser.add_argument("--prices", default="prices.json")
    parser.add_argument("--no-sentry", action="store_true")
    parser.add_argument("--keep-going", action="store_true", help="continue after a failed run")
    args = parser.parse_args()

    if args.no_sentry:
        tracing.init_sentry(dsn="", sample_rate=0.0)
    else:
        dsn_sent = tracing.init_sentry(release=args.release)
        if not dsn_sent:
            raise SystemExit(
                "SENTRY_DSN is not set, so nothing would reach Sentry. "
                "Set it, or pass --no-sentry for a local dry run."
            )

    settings = Settings.from_env()
    if settings.model.startswith("stub"):
        print(
            "WARNING: model is the stub fixture. The pipeline will work, but the token and "
            "latency numbers are synthetic and must not go in the post.\n"
        )

    tasks = load_tasks(args.tasks)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    provider = OpenAICompatibleProvider(settings)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    runs_path = out_dir / f"runs-{stamp}.jsonl"

    print(f"model={settings.model} base_url={settings.base_url} tasks={[t['id'] for t in tasks]} "
          f"modes={modes} repeats={args.repeats}\n")

    failures: list[str] = []
    with runs_path.open("w", encoding="utf-8") as sink:
        for repeat in range(1, args.repeats + 1):
            for task in tasks:
                for mode in modes:
                    agent = ShortsPacker(provider, settings, mode=mode, release=args.release)
                    try:
                        result = agent.run(task)
                    except Exception as error:  # a dead endpoint should not lose earlier runs
                        failures.append(f"{task['id']}/{mode}/#{repeat}: {error}")
                        print(f"  FAILED {task['id']} {mode} #{repeat}: {error}")
                        if not args.keep_going:
                            raise
                        continue
                    sink.write(json.dumps(result.metrics.to_dict(), ensure_ascii=False) + "\n")
                    sink.flush()
                    m = result.metrics
                    print(
                        f"  {task['id']:>3} {mode} #{repeat}: "
                        f"{m.latency_ms:7.0f} ms  turns={m.turns}  tools={m.tool_calls} "
                        f"dup={m.duplicate_tool_calls} broken={m.broken_tool_calls} "
                        f"in={m.input_tokens} out={m.output_tokens}  stop={m.stop_reason}"
                    )

    tracing.flush(timeout=15)

    runs = [
        RunMetrics(**json.loads(line))
        for line in runs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prices = load_prices(ROOT / args.prices) if (ROOT / args.prices).exists() else {}
    summary = markdown_summary(runs, prices)
    (out_dir / f"summary-{stamp}.md").write_text(summary + "\n", encoding="utf-8")

    print("\n" + summary + "\n")
    print(f"raw runs: {runs_path}")
    if failures:
        print(f"{len(failures)} run(s) failed:")
        for failure in failures:
            print("  " + failure)

    costs = [cost_per_run(r, prices) for r in runs]
    known = [c for c in costs if c is not None]
    if known:
        print(f"median cost per run: ${statistics.median(known):.6f} (price table: {args.prices})")


if __name__ == "__main__":
    main()
