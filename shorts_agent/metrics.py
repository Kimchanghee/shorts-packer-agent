"""One run's numbers, and the aggregation used for the before/after table."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Optional


@dataclass
class RunMetrics:
    task_id: str
    mode: str
    model: str
    provider: str
    release: str
    environment: str
    turns: int = 0
    tool_calls: int = 0
    duplicate_tool_calls: int = 0
    broken_tool_calls: int = 0
    repaired_arguments: int = 0
    cache_hits: int = 0
    tool_result_chars: int = 0
    largest_tool_result_chars: int = 0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    latency_ms: float = 0.0
    stop_reason: str = ""
    final_chars: int = 0
    trace_id: str = ""
    conversation_id: str = ""
    finished_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def _sum_or_none(values: Iterable[Optional[int]]) -> Optional[int]:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def aggregate(runs: list[RunMetrics]) -> dict[str, dict[str, Any]]:
    """Median and p95 per mode, with no invented values: missing stays None."""
    result: dict[str, dict[str, Any]] = {}
    for mode in sorted({r.mode for r in runs}):
        group = [r for r in runs if r.mode == mode]
        latencies = [r.latency_ms for r in group]
        entry: dict[str, Any] = {
            "runs": len(group),
            "latency_ms_p50": round(statistics.median(latencies), 1) if latencies else None,
            "latency_ms_p95": round(_percentile(latencies, 0.95), 1) if latencies else None,
            "turns_p50": statistics.median([r.turns for r in group]) if group else None,
            "tool_calls_total": sum(r.tool_calls for r in group),
            "tool_calls_p50": statistics.median([r.tool_calls for r in group]) if group else None,
            "duplicate_tool_calls_total": sum(r.duplicate_tool_calls for r in group),
            "broken_tool_calls_total": sum(r.broken_tool_calls for r in group),
            "cache_hits_total": sum(r.cache_hits for r in group),
            "repaired_arguments_total": sum(r.repaired_arguments for r in group),
            "tool_result_chars_p50": statistics.median(
                [r.tool_result_chars for r in group]
            )
            if group
            else None,
            "input_tokens_p50": statistics.median(
                [r.input_tokens for r in group if r.input_tokens is not None]
            )
            if any(r.input_tokens is not None for r in group)
            else None,
            "output_tokens_p50": statistics.median(
                [r.output_tokens for r in group if r.output_tokens is not None]
            )
            if any(r.output_tokens is not None for r in group)
            else None,
            "total_tokens_p50": statistics.median(
                [r.total_tokens for r in group if r.total_tokens is not None]
            )
            if any(r.total_tokens is not None for r in group)
            else None,
            "input_tokens_sum": _sum_or_none(r.input_tokens for r in group),
            "output_tokens_sum": _sum_or_none(r.output_tokens for r in group),
            "stop_reasons": sorted({r.stop_reason for r in group}),
        }
        result[mode] = entry
    return result
