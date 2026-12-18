#!/usr/bin/env python3
"""End-to-end test of the harness: same model behaviour, two harness versions.

    python tests/test_pipeline.py

No network, no API key, no Sentry account. The model is the stub fixture, so
what is asserted here is the harness, not model quality:

  * both versions reach a final script
  * v2 serves the repeated call from cache instead of paying for it again
  * v2 repairs ``"18s"`` to ``18``; v1 lets it fail
  * v1 hands the model the whole listing payload; v2 hands it the projection
  * both mark the run's stop reason and trace id
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shorts_agent import OpenAICompatibleProvider, Settings, ShortsPacker  # noqa: E402
from shorts_agent import tracing  # noqa: E402
from tests.stub_llm import serve  # noqa: E402


def main() -> None:
    tracing.init_sentry(dsn="", sample_rate=0.0)
    task = {
        "id": "pipeline",
        "product_id": "p-1003",
        "platform": "instagram-reels",
        "duration_s": 15,
        "tone": "direct",
        "goal": "two-part mic in one breath",
    }

    with serve("noisy") as base_url:
        os.environ["LLM_BASE_URL"] = base_url
        os.environ["LLM_MODEL"] = "stub-policy"
        settings = Settings.from_env()
        provider = OpenAICompatibleProvider(settings)

        v1 = ShortsPacker(provider, settings, mode="v1").run(task)
        v2 = ShortsPacker(provider, settings, mode="v2").run(task)

    print("v1:", v1.metrics.to_dict())
    print("v2:", v2.metrics.to_dict())

    assert v1.stop_reason == "final", v1.stop_reason
    assert v2.stop_reason == "final", v2.stop_reason
    assert v1.final_text and v2.final_text

    # the repeated fetch is paid for again in v1 and served from cache in v2
    assert v1.metrics.duplicate_tool_calls >= 1, "stub should have repeated a call"
    assert v1.metrics.cache_hits == 0
    assert v2.metrics.cache_hits >= 1, "v2 should have answered the repeat from cache"

    # "18s" fails in v1 and is repaired in v2
    assert v1.metrics.broken_tool_calls >= 1, "v1 should have hit the string duration"
    assert v1.metrics.repaired_arguments == 0
    assert v2.metrics.repaired_arguments >= 1, "v2 should have repaired '18s'"

    # the payload the model has to read
    assert v1.metrics.largest_tool_result_chars > v2.metrics.largest_tool_result_chars * 2, (
        v1.metrics.largest_tool_result_chars,
        v2.metrics.largest_tool_result_chars,
    )
    assert v2.metrics.tool_result_chars < v1.metrics.tool_result_chars

    # identity of the run
    assert len(v1.trace_id) == 32 and len(v2.trace_id) == 32
    assert v1.metrics.conversation_id != v2.metrics.conversation_id
    assert v1.metrics.release.endswith("0.1.0") and v2.metrics.release.endswith("0.2.0")

    print("\nOK: harness behaviour matches the story (cache, repair, payload size).")


if __name__ == "__main__":
    main()
