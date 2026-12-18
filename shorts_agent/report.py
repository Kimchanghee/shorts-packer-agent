"""Turn a runs file into the table that goes in the post.

Every cell is computed from the run records. When a provider did not report
token usage, or no price is known for the model, the cell says ``n/a`` instead
of guessing.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Optional

from .metrics import RunMetrics, aggregate


def load_runs(path: str | Path) -> list[RunMetrics]:
    runs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            runs.append(RunMetrics(**json.loads(line)))
    return runs


def load_prices(path: str | Path) -> dict[str, dict[str, float]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("models", {})


def cost_per_run(run: RunMetrics, prices: dict[str, dict[str, float]]) -> Optional[float]:
    price = prices.get(run.model)
    if not price or run.input_tokens is None or run.output_tokens is None:
        return None
    return (
        run.input_tokens / 1_000_000 * price["input_per_mtok"]
        + run.output_tokens / 1_000_000 * price["output_per_mtok"]
    )


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _delta(before: Optional[float], after: Optional[float]) -> str:
    if before in (None, 0) or after is None:
        return "n/a"
    change = (after - before) / before * 100
    return f"{change:+.1f}%"


def markdown_summary(runs: list[RunMetrics], prices: Optional[dict[str, dict[str, float]]] = None) -> str:
    prices = prices or {}
    grouped = aggregate(runs)
    modes = [m for m in ("v1", "v2") if m in grouped] or sorted(grouped)
    before, after = (grouped.get("v1"), grouped.get("v2")) if len(modes) == 2 else (None, None)

    for label, group in grouped.items():
        costs = [cost_per_run(r, prices) for r in runs if r.mode == label]
        costs = [c for c in costs if c is not None]
        group["cost_usd_p50"] = round(statistics.median(costs), 6) if costs else None

    rows = [
        ("Runs", "runs", 0),
        ("Latency p50 (ms)", "latency_ms_p50", 1),
        ("Latency p95 (ms)", "latency_ms_p95", 1),
        ("Model calls per run (p50)", "turns_p50", 0),
        ("Tool calls per run (p50)", "tool_calls_p50", 0),
        ("Duplicate tool calls (total)", "duplicate_tool_calls_total", 0),
        ("Broken tool calls (total)", "broken_tool_calls_total", 0),
        ("Arguments repaired (total)", "repaired_arguments_total", 0),
        ("Cache hits (total)", "cache_hits_total", 0),
        ("Tool result chars per run (p50)", "tool_result_chars_p50", 0),
        ("Input tokens per run (p50)", "input_tokens_p50", 0),
        ("Output tokens per run (p50)", "output_tokens_p50", 0),
        ("Cost per run, USD (p50)", "cost_usd_p50", 6),
    ]

    lines = []
    if before and after:
        lines.append("| Metric | v1 (before) | v2 (after) | Change |")
        lines.append("| --- | --- | --- | --- |")
        for title, key, digits in rows:
            b, a = before.get(key), after.get(key)
            lines.append(f"| {title} | {_fmt(b, digits)} | {_fmt(a, digits)} | {_delta(b, a)} |")
    else:
        header = " | ".join(grouped)
        lines.append(f"| Metric | {header} |")
        lines.append("| --- | " + " | ".join(" --- " for _ in grouped) + " |")
        for title, key, digits in rows:
            cells = " | ".join(_fmt(grouped[m].get(key), digits) for m in grouped)
            lines.append(f"| {title} | {cells} |")

    notes = []
    if any(r.input_tokens is None for r in runs):
        notes.append(
            "Some runs reported no token usage (the endpoint did not send a `usage` block). "
            "Those cells are `n/a`, not zero."
        )
    if before and after and before.get("stop_reasons") != after.get("stop_reasons"):
        notes.append(
            f"Stop reasons — v1: {', '.join(before['stop_reasons'])}; "
            f"v2: {', '.join(after['stop_reasons'])}."
        )
    if not prices:
        notes.append("Cost is `n/a`: no price table was given (see prices.json).")
    if any(r.model.startswith("stub") for r in runs):
        notes.append(
            "These runs used the stub fixture (`model=stub-*`). The harness paths are real, "
            "the token counts are synthetic — do not quote them."
        )
    if notes:
        lines.append("")
        lines.extend(f"> {note}" for note in notes)
    return "\n".join(lines)
