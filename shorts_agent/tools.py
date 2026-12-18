"""The tools the shorts agent can call.

Everything here is local and deterministic on purpose: the experiment is about
what the harness does with tool results, not about whether a scraper is up. The
catalog fixture is shaped like a real listing payload — long description, specs,
variants, shipping, reviews, FAQ — because that shape is the thing that hurts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BANNED_CLAIMS = [
    "best in the world",
    "100%",
    "no side effects",
    "cures",
    "guaranteed",
    "number one",
]

MIN_DURATION = 15
MAX_DURATION = 22


class ToolError(Exception):
    """A tool call that could not be served as asked."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., str]


def _catalog() -> dict:
    return json.loads((DATA_DIR / "catalog.json").read_text(encoding="utf-8"))


def _product(product_id: str) -> dict:
    for product in _catalog()["products"]:
        if product["id"] == product_id:
            return product
    raise ToolError("product_not_found", f"no product with id {product_id!r}")


def _compact_product(product: dict) -> str:
    """The four lines a script writer actually needs from a listing."""
    specs = product["specs"]
    in_stock = [v["color"] for v in product["variants"] if v["stock"] > 0]
    shipped = product["shipping"]
    return json.dumps(
        {
            "id": product["id"],
            "name": product["name"],
            "brand": product["brand"],
            "price_krw": product["price"]["amount"],
            "summary": product["description"].split(". ")[0] + ".",
            "key_specs": {
                "weight_g": specs["weight_g"],
                "material": specs["material"],
                "warranty_months": specs["warranty_months"],
            },
            "colors_in_stock": in_stock,
            "ships_in_days": shipped["usual_days"],
            "free_shipping_over_krw": shipped["free_over_krw"],
            "claims_to_avoid": product["compliance"]["banned_claims"],
            "disclosure_required": product["compliance"]["required_disclosure"],
        },
        ensure_ascii=False,
    )


def fetch_product(product_id: str, *, compact: bool = False) -> str:
    product = _product(product_id)
    if compact:
        return _compact_product(product)
    return json.dumps(product, ensure_ascii=False)


def get_review_sample(product_id: str, n: int = 4, *, compact: bool = False) -> str:
    product = _product(product_id)
    reviews = product["reviews"][: max(1, min(int(n), len(product["reviews"])))]
    if compact:
        return json.dumps(
            [{"rating": r["rating"], "text": r["text"]} for r in reviews], ensure_ascii=False
        )
    return json.dumps(reviews, ensure_ascii=False)


def timing_plan(duration_s: int) -> str:
    """Where the beats land in a 15-22 second vertical short."""
    if not isinstance(duration_s, int) or isinstance(duration_s, bool):
        raise ToolError("argument_invalid", "duration_s must be an integer number of seconds")
    if not MIN_DURATION <= duration_s <= MAX_DURATION:
        raise ToolError(
            "argument_out_of_range",
            f"duration_s must be between {MIN_DURATION} and {MAX_DURATION}, got {duration_s}",
        )
    hook = 2
    cta = 2
    body = duration_s - hook - cta
    return json.dumps(
        {
            "total_s": duration_s,
            "beats": [
                {"label": "hook", "start_s": 0, "end_s": hook},
                {"label": "body", "start_s": hook, "end_s": hook + body},
                {"label": "cta", "start_s": hook + body, "end_s": duration_s},
            ],
            "max_words": int(duration_s * 2.4),
        }
    )


def check_claims(draft: str, product_id: str) -> str:
    """Scan a draft for claims this listing must not make."""
    product = _product(product_id)
    banned = list(dict.fromkeys(BANNED_CLAIMS + product["compliance"]["banned_claims"]))
    lowered = (draft or "").lower()
    found = [claim for claim in banned if claim in lowered]
    return json.dumps(
        {
            "banned_claims_found": found,
            "compliant": not found,
            "disclosure_required": product["compliance"]["required_disclosure"],
            "draft_chars": len(draft or ""),
        },
        ensure_ascii=False,
    )


TOOLS: dict[str, Tool] = {
    "fetch_product": Tool(
        name="fetch_product",
        description="Fetch the product listing for a product id.",
        parameters={
            "type": "object",
            "properties": {"product_id": {"type": "string", "description": "e.g. p-1001"}},
            "required": ["product_id"],
        },
        handler=fetch_product,
    ),
    "get_review_sample": Tool(
        name="get_review_sample",
        description="Read a few buyer reviews, to find objections worth answering in the script.",
        parameters={
            "type": "object",
            "properties": {
                "product_id": {"type": "string"},
                "n": {"type": "integer", "default": 4},
            },
            "required": ["product_id"],
        },
        handler=get_review_sample,
    ),
    "timing_plan": Tool(
        name="timing_plan",
        description="Get beat timings for a 15-22 second vertical short.",
        parameters={
            "type": "object",
            "properties": {
                "duration_s": {"type": "integer", "minimum": 15, "maximum": 22}
            },
            "required": ["duration_s"],
        },
        handler=timing_plan,
    ),
    "check_claims": Tool(
        name="check_claims",
        description="Check a draft script for claims the listing must not make.",
        parameters={
            "type": "object",
            "properties": {"draft": {"type": "string"}, "product_id": {"type": "string"}},
            "required": ["draft", "product_id"],
        },
        handler=check_claims,
    ),
}


def tool_definitions() -> list[dict]:
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
        for t in TOOLS.values()
    ]


_INT_RE = re.compile(r"(-?\d+)")


def coerce_int(value: Any) -> int:
    """Accept 18, 18.0, "18" and "18s" — the model writes all four."""
    if isinstance(value, bool):
        raise ToolError("argument_invalid", "expected a number, got a boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        match = _INT_RE.search(value)
        if match:
            return int(match.group(1))
    raise ToolError("argument_invalid", f"expected an integer number of seconds, got {value!r}")


def call_tool(name: str, arguments: dict, *, normalize: bool) -> tuple[str, bool]:
    """Run a tool. Returns (result JSON, whether arguments were repaired).

    ``normalize=False`` is the v1 harness: arguments are passed through as the
    model wrote them, and anything that does not match the schema raises.
    ``normalize=True`` is the v2 harness: the one argument models actually get
    wrong (a duration written as ``"18s"``) is repaired before the call, and
    everything else still has to pass the schema.
    """
    if name not in TOOLS:
        raise ToolError("unknown_tool", f"no tool named {name!r}")
    handler = TOOLS[name].handler
    repaired = False

    if normalize and name in ("fetch_product", "get_review_sample"):
        # v2 asks the tool for the short version of a listing, not the whole row.
        arguments = {**arguments, "compact": True}

    if normalize and name == "timing_plan" and "duration_s" in arguments:
        original = arguments["duration_s"]
        coerced = coerce_int(original)
        if coerced != original:
            arguments = {**arguments, "duration_s": coerced}
            repaired = True

    if normalize:
        missing = [p for p in TOOLS[name].parameters.get("required", []) if p not in arguments]
        if missing:
            raise ToolError("argument_invalid", f"missing required argument(s): {', '.join(missing)}")

    return handler(**arguments), repaired
