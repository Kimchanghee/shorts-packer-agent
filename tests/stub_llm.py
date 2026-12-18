"""A stub OpenAI-compatible endpoint, for tests and for running without a model.

This is a fixture, not a model. It answers ``POST /v1/chat/completions`` by
walking a fixed sequence of tool calls so the harness — loop, spans, cache,
argument repair, error paths — can be exercised on a laptop with no GPU and no
API key. The ``usage`` block it returns is derived from character counts, so any
token number produced against the stub is synthetic and must not be quoted.
"""

from __future__ import annotations

import json
import re
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

STUB_MODEL = "stub-policy"

_PRODUCT_RE = re.compile(r"Product id:\s*(\S+)")
_DURATION_RE = re.compile(r"Duration:\s*(\d+)")

_DRAFT = (
    "HOOK (0-2s): Your phone mount is the reason your hands shake.\n"
    "BODY: This one clamps to 9.5 cm and rotates 360 degrees. "
    "The magnet holds a phone but not a tablet.\n"
    "CTA (last 2s): Link in the caption.\n"
    "ON-SCREEN: One hand, no wobble"
)

# First attempt carries a claim the listing is not allowed to make, so the
# check_claims tool has something to find and the agent has a reason to rewrite.
_BAD_DRAFT = _DRAFT.replace(
    "This one clamps to 9.5 cm", "The best in the world clamps to 9.5 cm"
)


def _sequence(policy: str) -> list[tuple[str, dict]]:
    if policy == "noisy":
        # What the v1 harness had to survive: the same fetch twice (the first
        # result fell out of attention), a duration written as a string, a
        # duration outside the brief, and a rewrite after a banned claim.
        return [
            ("fetch_product", {}),
            ("fetch_product", {}),
            ("timing_plan", {"duration_s": "18s"}),
            ("get_review_sample", {"n": 4}),
            ("timing_plan", {"duration_s": 30}),
            ("timing_plan", {"duration_s": 18}),
            ("check_claims", {"draft": _BAD_DRAFT}),
            ("check_claims", {"draft": _DRAFT}),
        ]
    return [
        ("fetch_product", {}),
        ("get_review_sample", {"n": 4}),
        ("timing_plan", {"duration_s": 18}),
        ("check_claims", {"draft": _DRAFT}),
    ]


def _decide(payload: dict, policy: str) -> dict:
    messages = payload.get("messages", [])
    user_text = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    product_id = (_PRODUCT_RE.search(user_text) or [None, "p-1001"])[1]  # type: ignore[index]
    duration = int((_DURATION_RE.search(user_text) or [None, "18"])[1])  # type: ignore[index]

    tool_messages = [m for m in messages if m.get("role") == "tool"]
    sequence = _sequence(policy)
    index = len(tool_messages)

    def usage(prompt: str, completion: str) -> dict:
        prompt_tokens = max(1, len(prompt) // 4)
        completion_tokens = max(1, len(completion) // 4)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    if index < len(sequence):
        name, extra = sequence[index]
        arguments = {"product_id": product_id}
        if name == "timing_plan":
            arguments = {"duration_s": extra["duration_s"]}
            if extra["duration_s"] == 18:
                arguments = {"duration_s": duration}
        arguments.update({k: v for k, v in extra.items() if k != "duration_s"})
        content = json.dumps({"step": index, "action": name}, ensure_ascii=False)
        return {
            "id": f"stub-{index}",
            "object": "chat.completion",
            "model": STUB_MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_stub_{index}",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                        ],
                    },
                }
            ],
            "usage": usage(user_text + json.dumps(tool_messages)[:2000], content),
        }

    return {
        "id": "stub-final",
        "object": "chat.completion",
        "model": STUB_MODEL,
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": _DRAFT}}
        ],
        "usage": usage(user_text + json.dumps(tool_messages)[:4000], _DRAFT),
    }


def make_server(policy: str = "polite", port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length", 0))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                payload = {}
            body = json.dumps(_decide(payload, policy)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:  # silence test output
            return

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


@contextmanager
def serve(policy: str = "polite") -> Iterator[str]:
    """Run the stub in a background thread and yield its base URL."""
    server = make_server(policy=policy)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def main() -> None:
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Stub OpenAI-compatible endpoint (test fixture).")
    parser.add_argument("--policy", default="polite", choices=["polite", "noisy"])
    parser.add_argument("--port", type=int, default=8077)
    args = parser.parse_args()
    server = make_server(policy=args.policy, port=args.port)
    host, port = server.server_address[:2]
    print(f"stub model '{STUB_MODEL}' on http://{host}:{port}/v1 (policy={args.policy})")
    print("export LLM_BASE_URL=http://%s:%s/v1  LLM_MODEL=%s" % (host, port, STUB_MODEL))
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
