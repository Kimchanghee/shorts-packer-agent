#!/usr/bin/env python3
"""Render the demo video from recorded runs and the real Sentry screenshots.

Every number and every line of terminal output in the video comes from

  * demo/capture-t1-v1.jsonl / demo/capture-t1-v2.jsonl  (live runs, real timing)
  * results/summary-final.md                             (30-run medians)
  * screenshots/01..07.png                               (the Sentry project itself)

Nothing is drawn that did not happen. Where the video shows a single live run
next to the 30-run medians, the captions say which is which.

    python demo/render_video.py --out demo/shorts-packer-demo.mp4
    python demo/render_video.py --stills 3,12,25,38,47,57,66   # inspect frames
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "screenshots"
CAPTURES = ROOT / "demo"

W, H = 1920, 1080
FPS = 30

# ---------------------------------------------------------------- palette
BG_TOP = (10, 12, 16)
BG_BOT = (16, 21, 29)
PANEL = (17, 21, 28)
PANEL_2 = (13, 17, 23)
BORDER = (38, 46, 58)
TEXT = (230, 235, 242)
MUTED = (139, 150, 166)
DIM = (110, 120, 136)
PURPLE = (167, 139, 250)
PURPLE_D = (109, 40, 217)
GREEN = (52, 211, 153)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
BLUE = (96, 165, 250)

FONT_DIR = Path("/usr/share/fonts/truetype/liberation")
SANS = str(FONT_DIR / "LiberationSans-Regular.ttf")
SANS_B = str(FONT_DIR / "LiberationSans-Bold.ttf")
MONO = str(FONT_DIR / "LiberationMono-Regular.ttf")
MONO_B = str(FONT_DIR / "LiberationMono-Bold.ttf")

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]


# ---------------------------------------------------------------- helpers
def clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def ease_out(x: float) -> float:
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def ease_in_out(x: float) -> float:
    x = clamp01(x)
    return 4 * x**3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def appear(t: float, start: float, dur: float = 0.5) -> float:
    """0->1 with easing, clamped."""
    return ease_out((t - start) / dur)


def lerp(a: float, b: float, k: float) -> float:
    return a + (b - a) * k


def mix(c1, c2, k: float):
    k = clamp01(k)
    return tuple(int(round(lerp(a, b, k))) for a, b in zip(c1, c2))


def make_bg() -> Image.Image:
    img = Image.new("RGB", (W, H), BG_TOP)
    d = ImageDraw.Draw(img)
    for y in range(H):
        d.line([(0, y), (W, y)], fill=mix(BG_TOP, BG_BOT, y / H))
    # a soft purple glow top-right and a cool one bottom-left
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([W - 620, -420, W + 260, 380], fill=(34, 22, 58))
    gd.ellipse([-380, H - 460, 520, H + 320], fill=(12, 28, 34))
    glow = glow.filter(ImageFilter.GaussianBlur(160))
    return Image.blend(img, Image.blend(img, glow, 0.55), 0.6)


BG = make_bg()


def text_run(draw, xy, s, f, fill, spacing=0.0):
    """Draw text with optional letter spacing; returns width."""
    x, y = xy
    if spacing <= 0:
        draw.text((x, y), s, font=f, fill=fill)
        return draw.textlength(s, font=f)
    for ch in s:
        draw.text((x, y), ch, font=f, fill=fill)
        x += draw.textlength(ch, font=f) + spacing
    return x - xy[0]


def text_w(s, f, spacing=0.0) -> float:
    w = sum(ImageFont.FreeTypeFont.getlength(f, ch) for ch in s) if spacing else f.getlength(s)
    return w + spacing * max(0, len(s) - 1)


def panel(draw, box, radius=18, fill=PANEL, outline=BORDER, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def pill(draw, xy_center, label, f, fg, bg, pad_x=16, pad_y=9, radius=999, outline=None):
    w = f.getlength(label)
    x, y = xy_center
    box = [x - w / 2 - pad_x, y - pad_y - f.size * 0.62, x + w / 2 + pad_x, y + pad_y + f.size * 0.38]
    draw.rounded_rectangle(box, radius=radius, fill=bg, outline=outline)
    draw.text((x - w / 2, y - f.size * 0.72), label, font=f, fill=fg)
    return box


def fmt_int(n: int) -> str:
    return f"{n:,}"


def short_tokens(n):
    if n is None:
        return "?"
    return f"{n/1000:.1f}K" if n >= 1000 else str(n)


# ---------------------------------------------------------------- data
def load_capture(task: str, mode: str) -> dict:
    path = CAPTURES / f"capture-{task}-{mode}.jsonl"
    return json.loads(path.read_text(encoding="utf-8"))


def load_summary() -> dict:
    """Read the medians straight out of results/summary-final.md."""
    text = (ROOT / "results" / "summary-final.md").read_text(encoding="utf-8")
    rows = {}
    for line in text.splitlines():
        m = re.match(r"\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", line)
        if not m:
            continue
        metric, v1, v2, change = (c.strip() for c in m.groups())
        if metric.lower() in ("metric", "---") or set(metric) <= {"-"}:
            continue
        rows[metric] = {"v1": v1, "v2": v2, "change": change}

    def num(metric):
        row = rows[metric]
        f = lambda s: float(s.replace(",", "").replace("$", "").replace("%", ""))
        return f(row["v1"]), f(row["v2"]), row["change"]

    return {
        "runs": num("Runs"),
        "p50": num("Latency p50 (ms)"),
        "p95": num("Latency p95 (ms)"),
        "input": num("Input tokens per run (p50)"),
        "output": num("Output tokens per run (p50)"),
        "cost": num("Cost per run, USD (p50)"),
        "tool_chars": num("Tool result chars per run (p50)"),
        "dup": num("Duplicate tool calls (total)"),
        "broken": num("Broken tool calls (total)"),
        "calls": num("Model calls per run (p50)"),
        "table": rows,
    }


SUMMARY = load_summary()
CAP_V1 = load_capture("t1", "v1")
CAP_V2 = load_capture("t1", "v2")
SHOT = {p.name[:2]: Image.open(p).convert("RGBA") for p in sorted(SHOTS.glob("*.png"))}


# ---------------------------------------------------------------- captions
# (start, end, text) in GLOBAL video seconds
CAPTIONS = [
    (6.9, 14.2, "Same prompt. Same model. Same four tools. Only the harness around the tool calls differs."),
    (14.6, 24.4, "A live run of v1, recorded at 1x — watch how big the prompt is on each model call."),
    (24.4, 32.4, "fetch_product hands back 3,459 characters of listing, and every later turn carries it again."),
    (32.4, 37.4, "The same brief in Sentry: five chat spans, one trace, 15 spans in total."),
    (37.4, 42.4, "Prompt size climbs 555 → 3.5K tokens inside a single run. That is the staircase."),
    (42.4, 51.4, "v2, same brief: 555 → 1.9K. fetch_product returns 477 bytes, not 3,459 characters."),
    (51.4, 57.2, "30 runs — 5 briefs × 2 versions × 3 repeats — median per run, measured today."),
    (57.2, 63.6, "Latency barely moved. The payload did: 3,450 fewer input tokens on every run."),
]


def draw_caption(draw, t):
    for start, end, text in CAPTIONS:
        if not text or not (start <= t < end):
            continue
        k = min(appear(t, start, 0.35), 1 - appear(t, end - 0.3, 0.3))
        if k <= 0:
            continue
        f = font(SANS, 27)
        w = f.getlength(text)
        x = (W - w) / 2
        y = H - 62
        box = [x - 26, y - 14, x + w + 26, y + 44]
        veil = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        vd = ImageDraw.Draw(veil)
        vd.rounded_rectangle(box, radius=12, fill=(6, 8, 12, int(185 * k)))
        return veil, (x, y, text, f, k)
    return None


def apply_caption(img: Image.Image, t: float) -> Image.Image:
    drawn = draw_caption(img, t)
    if not drawn:
        return img
    veil, (x, y, text, f, k) = drawn
    img = Image.alpha_composite(img.convert("RGBA"), veil)
    d = ImageDraw.Draw(img)
    d.text((x, y), text, font=f, fill=mix(BG_TOP, TEXT, k))
    return img


# ---------------------------------------------------------------- scene 1: title
def scene_title(t: float) -> Image.Image:
    img = BG.copy().convert("RGBA")
    d = ImageDraw.Draw(img)

    k1 = appear(t, 0.15, 0.7)
    kicker = "SENTRY AGENT TRACING CHALLENGE"
    fk = font(SANS_B, 24)
    kw = text_w(kicker, fk, 4)
    d.text(((W - kw) / 2, 250 - 16 * (1 - k1)), "", font=fk, fill=PURPLE)
    text_run(d, ((W - kw) / 2, 250 - 16 * (1 - k1)), kicker, fk, mix(BG_TOP, PURPLE, k1), 4)

    lines = ["35% of my agent's input tokens", "went to the same product page"]
    f1 = font(SANS_B, 76)
    for i, line in enumerate(lines):
        k = appear(t, 0.45 + i * 0.22, 0.7)
        w = f1.getlength(line)
        d.text(((W - w) / 2, 340 + i * 96 - 20 * (1 - k)), line, font=f1, fill=mix(BG_TOP, TEXT, k))

    k3 = appear(t, 1.15, 0.7)
    sub = "ShortsPacker — a product-shorts script agent, 30 runs against gemini-3.5-flash"
    f2 = font(SANS, 32)
    w = f2.getlength(sub)
    d.text(((W - w) / 2, 590), sub, font=f2, fill=mix(BG_TOP, MUTED, k3))

    # the three numbers that carry the story
    stats = [
        ("input tokens", "−35.1%", AMBER),
        ("tool-result bytes", "−73.2%", GREEN),
        ("cost per run", "−28.5%", PURPLE),
    ]
    fnum = font(SANS_B, 54)
    flab = font(SANS, 23)
    xs = [W / 2 - 420, W / 2, W / 2 + 420]
    for (lab, val, col), x in zip(stats, xs):
        k = appear(t, 1.7 + 0.12 * xs.index(x), 0.6)
        vw = fnum.getlength(val)
        d.text((x - vw / 2, 700 + 14 * (1 - k)), val, font=fnum, fill=mix(BG_TOP, col, k))
        lw = flab.getlength(lab)
        d.text((x - lw / 2, 775), lab, font=flab, fill=mix(BG_TOP, MUTED, k))

    k5 = appear(t, 2.6, 0.8)
    foot = "median per run · 15 runs per version · 2026-12-18 · results/summary-final.md"
    f3 = font(MONO, 20)
    w = f3.getlength(foot)
    d.text(((W - w) / 2, 880), foot, font=f3, fill=mix(BG_TOP, DIM, k5))

    d.line([(W / 2 - 320, 840), (W / 2 + 320, 840)], fill=mix(BG_TOP, BORDER, k5), width=1)
    return img


# ---------------------------------------------------------------- scene 2: the two harnesses
def scene_versions(t: float) -> Image.Image:
    img = BG.copy().convert("RGBA")
    d = ImageDraw.Draw(img)

    head = "Two harnesses, one agent"
    f = font(SANS_B, 54)
    k = appear(t, 0.05, 0.6)
    d.text((120, 120 - 14 * (1 - k)), head, font=f, fill=mix(BG_TOP, TEXT, k))
    sub = "v1 is what I wrote first. v2 is v1 with one rule: never hand the model what it does not need."
    f2 = font(SANS, 27)
    d.text((120, 196), sub, font=f2, fill=mix(BG_TOP, MUTED, appear(t, 0.3, 0.6)))

    cards = [
        {
            "x": 120,
            "title": "v1",
            "release": "shorts-packer@0.1.0",
            "tag": "before",
            "tag_col": RED,
            "rows": [
                ("tool result", "the whole listing row", "3,459 chars"),
                ("conversation", "history resends it every turn", "+3.4 kB per turn"),
                ("guards", "none", "failures look green"),
            ],
        },
        {
            "x": W - 120 - 800,
            "title": "v2",
            "release": "shorts-packer@0.2.0",
            "tag": "after",
            "tag_col": GREEN,
            "rows": [
                ("tool result", "a projection of it", "477 chars"),
                ("conversation", "same prompt, smaller payload", "−3,450 tokens"),
                ("guards", "cache · repair · red spans", "0 fired in 30 runs"),
            ],
        },
    ]
    fT = font(SANS_B, 42)
    fR = font(MONO, 20)
    fItem = font(SANS, 25)
    fVal = font(MONO_B, 22)
    for card in cards:
        k = appear(t, 0.5 + (0 if card["x"] < 500 else 0.25), 0.7)
        box = [card["x"], 276 + 18 * (1 - k), card["x"] + 800, 862 + 18 * (1 - k)]
        panel(d, box, radius=20, fill=PANEL, outline=mix(BG_TOP, BORDER, k))
        d.text((box[0] + 40, box[1] + 34), card["title"], font=fT, fill=mix(BG_TOP, TEXT, k))
        d.text((box[0] + 40 + fT.getlength(card["title"]) + 18, box[1] + 52), card["release"], font=fR,
               fill=mix(BG_TOP, MUTED, k))
        pill(d, (box[2] - 90, box[1] + 62), card["tag"], font(SANS_B, 20),
             mix(BG_TOP, card["tag_col"], k), (0, 0, 0, 0), outline=mix(BG_TOP, card["tag_col"], k))
        for i, (label, item, val) in enumerate(card["rows"]):
            kk = appear(t, 0.9 + 0.18 * i + (0 if card["x"] < 500 else 0.25), 0.5)
            y = box[1] + 146 + i * 152
            d.text((box[0] + 40, y), label.upper(), font=font(SANS_B, 18), fill=mix(BG_TOP, DIM, kk))
            d.text((box[0] + 40, y + 34), item, font=fItem, fill=mix(BG_TOP, TEXT, kk))
            d.text((box[0] + 40, y + 76), val, font=fVal, fill=mix(BG_TOP, card["tag_col"], kk))

    k = appear(t, 1.9, 0.7)
    eq = "identical: system prompt · four tools · model · five briefs"
    feq = font(MONO, 22)
    w = feq.getlength(eq)
    d.rounded_rectangle([W / 2 - w / 2 - 24, 900, W / 2 + w / 2 + 24, 956], radius=14, fill=(0, 0, 0, 0),
                        outline=mix(BG_TOP, PURPLE, k))
    d.text((W / 2 - w / 2, 914), eq, font=feq, fill=mix(BG_TOP, PURPLE, k))
    return img


# ---------------------------------------------------------------- scene 3: live terminal
TERM_X, TERM_Y, TERM_W, TERM_H = 90, 130, 1180, 800


def terminal_lines(cap: dict) -> list[dict]:
    """Flatten a capture into display lines with the character data they carry."""
    out = []
    for entry in cap["lines"]:
        kind = entry["kind"]
        if kind == "final":
            for line in entry["text"].split("\n"):
                out.append({"t": entry["t"], "kind": "final", "text": line})
        else:
            out.append(dict(entry))
    return out


def scene_terminal(t: float) -> Image.Image:
    img = BG.copy().convert("RGBA")
    d = ImageDraw.Draw(img)
    cap = CAP_V1
    start = 1.4  # when the run starts on screen
    scale = 1.0

    # header
    fh = font(SANS_B, 40)
    k = appear(t, 0.0, 0.5)
    d.text((TERM_X + 30, 46), "A live run of v1", font=fh, fill=mix(BG_TOP, TEXT, k))
    sub = "terminal output of demo/record_demo.py, real timing, no cuts"
    d.text((TERM_X + 30 + fh.getlength("A live run of v1") + 24, 62), sub, font=font(SANS, 24),
           fill=mix(BG_TOP, MUTED, k))

    # window
    kk = appear(t, 0.1, 0.6)
    panel(d, [TERM_X, TERM_Y, TERM_X + TERM_W, TERM_Y + TERM_H], radius=16, fill=(8, 11, 16),
          outline=mix(BG_TOP, BORDER, kk))
    d.rounded_rectangle([TERM_X, TERM_Y, TERM_X + TERM_W, TERM_Y + 46], radius=16, fill=(15, 19, 26))
    d.rectangle([TERM_X, TERM_Y + 30, TERM_X + TERM_W, TERM_Y + 46], fill=(15, 19, 26))
    for i, col in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse([TERM_X + 20 + i * 24, TERM_Y + 16, TERM_X + 32 + i * 24, TERM_Y + 28], fill=col)
    d.text((TERM_X + 110, TERM_Y + 13), "shorts-packer — 80x24", font=font(MONO, 18), fill=MUTED)

    fx = TERM_X + 26
    fy = TERM_Y + 66
    lh = 30
    fmono = font(MONO, 20)
    fmono_b = font(MONO_B, 20)
    right_reserve = 150
    max_px = TERM_W - 52 - right_reserve

    def fit(s: str, f, px: float = max_px) -> str:
        if f.getlength(s) <= px:
            return s
        cut = s
        while cut and f.getlength(cut + "…") > px:
            cut = cut[:-1]
        return cut + "…"

    lines = terminal_lines(cap)
    elapsed = (t - start) * scale
    shown = [ln for ln in lines if ln["t"] <= elapsed]
    y = fy
    seen_final = False
    seen_summary = False
    for ln in shown:
        kind = ln["kind"]
        age = elapsed - ln["t"]
        if kind == "final" and not seen_final:
            seen_final = True
            d.text((fx, y), "--- final script ---", font=fmono, fill=DIM)
            y += lh
        if kind == "summary" and not seen_summary:
            seen_summary = True
            d.text((fx, y), "--- run ---", font=fmono, fill=DIM)
            y += lh
        if kind == "cmd":
            full = ln["text"][2:] if ln["text"].startswith("$ ") else ln["text"]
            typed = full[: int(len(full) * clamp01(age / 0.8))]
            d.text((fx, y), "$ ", font=fmono_b, fill=GREEN)
            d.text((fx + fmono.getlength("$ "), y), typed, font=fmono, fill=TEXT)
            if age < 0.8:
                cw = fmono.getlength(typed)
                d.rectangle([fx + 26 + cw + 2, y - 1, fx + 26 + cw + 12, y + 22], fill=TEXT)
        elif kind == "head":
            d.text((fx, y), ln["text"], font=font(MONO_B, 20), fill=PURPLE)
        elif kind == "chat":
            head = f"turn {ln['text'].split()[1]}"
            rest = ln["text"][len(head):]
            d.text((fx, y), head, font=fmono_b, fill=TEXT)
            d.text((fx + fmono.getlength(head), y), fit(rest, fmono), font=fmono, fill=(200, 208, 220))
            tok = short_tokens(ln.get("prompt_tokens"))
            tw = fmono_b.getlength(tok)
            d.text((TERM_X + TERM_W - 26 - tw, y), tok, font=fmono_b, fill=AMBER)
        elif kind == "tool":
            big = ln.get("chars", 0) > 1000
            limit = max_px - (145 if big else 0)
            d.text((fx, y), fit(ln["text"], fmono, limit), font=fmono,
                   fill=(150, 160, 175) if not big else (235, 190, 150))
            if big:
                mark = "whole listing"
                mw = fmono.getlength(mark)
                d.rounded_rectangle([TERM_X + TERM_W - 26 - mw - 20, y - 3, TERM_X + TERM_W - 20, y + 24],
                                    radius=8, fill=(60, 32, 20), outline=(150, 90, 50))
                d.text((TERM_X + TERM_W - 26 - mw - 10, y), mark, font=fmono, fill=(240, 170, 120))
        elif kind == "final":
            d.text((fx + 8, y), fit(ln["text"], fmono, max_px - 8), font=fmono, fill=(190, 226, 200))
        elif kind == "summary":
            d.text((fx, y), fit(ln["text"], fmono_b, max_px + 120), font=fmono_b, fill=GREEN)
        y += lh
        if y > TERM_Y + TERM_H - 26:
            break

    # right column: prompt tokens per model call
    rx = TERM_X + TERM_W + 40
    rw = W - rx - 90
    panel(d, [rx, TERM_Y, rx + rw, TERM_Y + TERM_H], radius=16, fill=PANEL, outline=mix(BG_TOP, BORDER, kk))
    d.text((rx + 30, TERM_Y + 26), "PROMPT TOKENS PER CALL", font=font(SANS_B, 19), fill=DIM)

    calls = [ln for ln in shown if ln["kind"] == "chat" and ln.get("prompt_tokens")]
    top = TERM_Y + 90
    bottom = TERM_Y + TERM_H - 200
    max_tok = 4000.0
    n_slots = 5
    slot_w = (rw - 60) / n_slots
    for i in range(n_slots):
        bx = rx + 30 + i * slot_w
        d.line([(bx + slot_w * 0.15, bottom), (bx + slot_w * 0.85, bottom)], fill=(45, 53, 66), width=1)
    for i, ln in enumerate(calls):
        kkk = ease_out(((elapsed - ln["t"]) / 0.45))
        tok = ln["prompt_tokens"]
        hgt = (tok / max_tok) * (bottom - top) * kkk
        bx = rx + 30 + i * slot_w
        col = AMBER if i == len(calls) - 1 else (196, 158, 90)
        d.rounded_rectangle([bx + slot_w * 0.15, bottom - hgt, bx + slot_w * 0.85, bottom], radius=6, fill=col)
        if kkk > 0.9:
            lab = short_tokens(tok)
            d.text((bx + slot_w * 0.5 - fmono.getlength(lab) / 2, bottom - hgt - 28), lab,
                   font=fmono, fill=TEXT)

    # running total
    total = sum(ln["prompt_tokens"] for ln in calls)
    d.text((rx + 30, TERM_Y + TERM_H - 150), "input tokens billed", font=font(SANS, 20), fill=MUTED)
    d.text((rx + 30, TERM_Y + TERM_H - 120), fmt_int(total), font=font(SANS_B, 46), fill=TEXT)

    note = "each call resends the whole history"
    d.text((rx + 30, TERM_Y + TERM_H - 56), note, font=font(SANS, 19), fill=DIM)
    return img


# ---------------------------------------------------------------- scenes 4/5: Sentry
def sentry_scene(t: float, shot_key: str, title: str, sub: str, chips: list[str],
                 spot: tuple[int, int, int, int], note: str, tint) -> Image.Image:
    img = BG.copy().convert("RGBA")
    shot = SHOT[shot_key].copy()
    # dim everything but the numbers column, so the eye lands where the finding is
    veil = Image.new("RGBA", shot.size, (5, 7, 12, 165))
    dimmed = Image.alpha_composite(shot, veil)
    dimmed.paste(shot.crop(spot), spot[:2])
    img.paste(dimmed, (0, 0))
    d = ImageDraw.Draw(img)

    k = appear(t, 0.0, 0.6)
    # spotlight border pulses once
    p = 1 + 0.5 * math.sin(clamp01((t - 0.3) / 1.6) * math.pi)
    x0, y0, x1, y1 = spot
    for i in range(3):
        grow = 3 + i * 3
        d.rounded_rectangle([x0 - grow, y0 - grow, x1 + grow, y1 + grow], radius=12, outline=mix(BG_TOP, tint, 0.25 * k / (i + 1)))
    d.rounded_rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], radius=12, outline=mix(BG_TOP, tint, 0.85 * k), width=2)

    # title card over the dimmed chrome
    panel(d, [60, 50, 60 + 1120, 50 + 92], radius=14, fill=(9, 12, 17, 235), outline=(50, 58, 72))
    d.text((86, 66), title, font=font(SANS_B, 34), fill=TEXT)
    d.text((86, 108), sub, font=font(MONO, 19), fill=MUTED)
    d.rounded_rectangle([60, 50, 68, 50 + 92], radius=4, fill=tint)

    # bottom chips
    fy = 900
    fchip = font(MONO_B, 24)
    fx = 60
    for i, chip in enumerate(chips):
        kk = appear(t, 0.5 + i * 0.35, 0.5)
        w = fchip.getlength(chip)
        y = fy + i * 58 - 10 * (1 - kk)
        d.rounded_rectangle([fx, y - 10, fx + w + 40, y + 40], radius=12, fill=(14, 18, 25, 235),
                            outline=mix((14, 18, 25), tint, kk))
        d.text((fx + 20, y), chip, font=fchip, fill=mix(BG_TOP, TEXT, kk))
        d.rounded_rectangle([fx, y - 10, fx + 6, y + 40], radius=3, fill=mix(BG_TOP, tint, kk))

    kn = appear(t, 1.0, 0.7)
    tag = note
    tw = font(MONO, 20).getlength(tag)
    d.rounded_rectangle([W - 60 - tw - 36, 56, W - 60, 106], radius=12, fill=(9, 12, 17, 235),
                        outline=mix((9, 12, 17), tint, 0.7 * kn))
    d.text((W - 60 - tw - 18, 70), tag, font=font(MONO, 20), fill=mix(BG_TOP, TEXT, kn))
    return img


def scene_v1_trace(t: float) -> Image.Image:
    return sentry_scene(
        t,
        "03",
        "v1 in Sentry — Conversation short-t1-acff3b37",
        "Agents → Conversation → Timeline · release shorts-packer@0.1.0 · environment gemini-3.5-flash",
        ["chat spans: 555 → 1.7K → 2K → 2.2K → 3.5K tokens",
         "fetch_product: 3.46 kB ($0.0172 total)"],
        (1230, 196, 1500, 668),
        "one run · five model calls · 15 spans",
        AMBER,
    )


def scene_v2_trace(t: float) -> Image.Image:
    return sentry_scene(
        t,
        "05",
        "v2 in Sentry — Conversation short-t1-882b2dbf",
        "same brief · release shorts-packer@0.2.0 · same environment · same 15 spans",
        ["chat spans: 555 → 939 → 1K → 1.3K → 1.9K tokens",
         "fetch_product: 477 B ($0.0107 total)"],
        (1230, 196, 1500, 668),
        "one run · five model calls · 15 spans",
        GREEN,
    )


# ---------------------------------------------------------------- scene 6: 30 runs
def scene_results(t: float) -> Image.Image:
    img = BG.copy().convert("RGBA")
    d = ImageDraw.Draw(img)
    k = appear(t, 0.0, 0.6)
    d.text((120, 96), "30 runs, median per run", font=font(SANS_B, 52), fill=mix(BG_TOP, TEXT, k))
    d.text((120, 166), "5 briefs × 2 versions × 3 repeats · gemini-3.5-flash · temperature 0.2 · max_tokens 4096",
           font=font(SANS, 24), fill=mix(BG_TOP, MUTED, appear(t, 0.2, 0.6)))

    row = SUMMARY
    rows = [
        ("Input tokens per run", fmt_int(int(round(row["input"][0]))), fmt_int(int(round(row["input"][1]))), "−35.1%", AMBER),
        ("Tool-result chars per run", fmt_int(int(round(row["tool_chars"][0]))), fmt_int(int(round(row["tool_chars"][1]))), "−73.2%", GREEN),
        ("Cost per run", f"${row['cost'][0]:.5f}", f"${row['cost'][1]:.5f}", "−28.5%", PURPLE),
        ("Latency p50", f"{row['p50'][0]:,.0f} ms", f"{row['p50'][1]:,.0f} ms", "−4.4% noise", MUTED),
        ("Latency p95", f"{row['p95'][0]:,.0f} ms", f"{row['p95'][1]:,.0f} ms", "−20.7%", BLUE),
        ("Duplicate tool calls", "0", "0", "none to fix", MUTED),
        ("Broken tool calls", "0", "0", "none to fix", MUTED),
        ("Ended with a final script", "15/15", "15/15", "both", GREEN),
    ]

    x0, x1 = 120, 1160
    y = 240
    fhdr = font(SANS_B, 19)
    d.text((x0, y), "METRIC", font=fhdr, fill=DIM)
    d.text((x0 + 470, y), "v1 · 0.1.0", font=fhdr, fill=DIM)
    d.text((x0 + 690, y), "v2 · 0.2.0", font=fhdr, fill=DIM)
    d.text((x0 + 890, y), "CHANGE", font=fhdr, fill=DIM)
    y += 40
    for i, (label, v1, v2, change, col) in enumerate(rows):
        kk = appear(t, 0.35 + i * 0.16, 0.5)
        if kk <= 0:
            continue
        rh = 62
        if i % 2 == 0:
            d.rounded_rectangle([x0 - 16, y - 8 + 6 * (1 - kk), x1 + 10, y + rh - 18 + 6 * (1 - kk)],
                                radius=10, fill=(16, 20, 27))
        d.text((x0, y + 8), label, font=font(SANS, 25), fill=mix(BG_TOP, TEXT, kk))
        d.text((x0 + 470, y + 8), v1, font=font(MONO, 23), fill=DIM)
        d.text((x0 + 690, y + 8), v2, font=font(MONO_B, 23), fill=mix(BG_TOP, TEXT, kk))
        d.text((x0 + 890, y + 8), change, font=font(MONO_B, 23), fill=mix(BG_TOP, col, kk))
        y += rh

    # right: the one line that matters
    rx = 1290
    kkk = appear(t, 1.6, 0.8)
    panel(d, [rx, 240, W - 120, 760], radius=18, fill=PANEL, outline=mix(BG_TOP, AMBER, 0.5 * kkk))
    d.text((rx + 40, 280), "WHAT ACTUALLY MOVED", font=font(SANS_B, 19), fill=DIM)
    d.text((rx + 40, 330), "−3,450", font=font(SANS_B, 88), fill=mix(BG_TOP, AMBER, kkk))
    d.text((rx + 40, 430), "input tokens per run", font=font(SANS, 27), fill=mix(BG_TOP, TEXT, kkk))
    d.text((rx + 40, 470), "the model re-reading a listing", font=font(SANS, 23), fill=MUTED)
    d.text((rx + 40, 500), "it had already read.", font=font(SANS, 23), fill=MUTED)
    d.line([(rx + 40, 560), (W - 160, 560)], fill=BORDER)
    d.text((rx + 40, 586), "not a faster model:", font=font(SANS, 22), fill=MUTED)
    d.text((rx + 40, 616), "the same 5 calls,", font=font(SANS_B, 24), fill=TEXT)
    d.text((rx + 40, 650), "35% smaller prompts.", font=font(SANS_B, 24), fill=TEXT)

    foot = "Sentry's own estimate for the 30 runs: $0.431 — matches $0.4305 computed from Google's list price."
    d.text((120, 812), foot, font=font(SANS, 21), fill=mix(BG_TOP, MUTED, appear(t, 2.4, 0.7)))
    return img


# ---------------------------------------------------------------- scene 7: end
def scene_end(t: float) -> Image.Image:
    img = BG.copy().convert("RGBA")
    d = ImageDraw.Draw(img)
    k1 = appear(t, 0.05, 0.7)
    head = "Code, raw runs, screenshots"
    f = font(SANS_B, 46)
    d.text((W / 2 - f.getlength(head) / 2, 300 - 12 * (1 - k1)), head, font=f, fill=mix(BG_TOP, TEXT, k1))

    links = [
        ("github.com/Kimchanghee/shorts-packer-agent", "agent + demo/recorder + results/runs-final.jsonl", PURPLE),
        ("Sentry · waiym / shorts-packer", "every trace in the screenshots, 30 runs", GREEN),
        ("dev.to · @kimchanghee", "the write-up for the Sentry Agent Tracing Challenge", AMBER),
    ]
    y = 410
    for i, (url, sub, col) in enumerate(links):
        k = appear(t, 0.35 + 0.2 * i, 0.6)
        d.rounded_rectangle([W / 2 - 560, y, W / 2 + 560, y + 96], radius=14, fill=PANEL,
                            outline=mix(BG_TOP, BORDER, k))
        d.rounded_rectangle([W / 2 - 560, y, W / 2 - 552, y + 96], radius=4, fill=mix(BG_TOP, col, k))
        d.text((W / 2 - 520, y + 18), url, font=font(MONO_B, 27), fill=mix(BG_TOP, TEXT, k))
        d.text((W / 2 - 520, y + 56), sub, font=font(SANS, 21), fill=mix(BG_TOP, MUTED, k))
        y += 116

    k2 = appear(t, 1.2, 0.8)
    tail = "recorded 2026-12-18 · real runs, real traces, no mock-ups"
    d.text((W / 2 - font(MONO, 20).getlength(tail) / 2, 830), tail, font=font(MONO, 20),
           fill=mix(BG_TOP, DIM, k2))
    return img


# ---------------------------------------------------------------- timeline
SCENES = [
    (0.0, 6.6, scene_title),
    (6.6, 14.0, scene_versions),
    (14.0, 32.0, scene_terminal),
    (32.0, 42.0, scene_v1_trace),
    (42.0, 51.0, scene_v2_trace),
    (51.0, 63.0, scene_results),
    (63.0, 69.5, scene_end),
]
DURATION = SCENES[-1][1]
FADE = 0.5


def frame_at(t: float) -> Image.Image:
    idx = 0
    for i, (a, b, _) in enumerate(SCENES):
        if a <= t < b:
            idx = i
            break
    else:
        idx = len(SCENES) - 1
    a, b, fn = SCENES[idx]
    img = fn(t - a)
    # crossfade into the next scene at the tail of this one
    if idx + 1 < len(SCENES) and t > b - FADE:
        nxt = SCENES[idx + 1][2]
        k = ease_in_out((t - (b - FADE)) / FADE)
        other = nxt(t - b)
        img = Image.blend(img.convert("RGB"), other.convert("RGB"), k).convert("RGBA")
    # captions use global video time, so they are drawn after the blend
    return apply_caption(img.convert("RGB"), t).convert("RGB")


def render(out: Path, fps: int = FPS) -> None:
    total = int(DURATION * fps)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "21",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin
    for i in range(total):
        t = i / fps
        proc.stdin.write(frame_at(t).tobytes())
        if i % 150 == 0:
            print(f"  {i}/{total} frames ({t:.1f}s)", file=sys.stderr, flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit("ffmpeg failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(CAPTURES / "shorts-packer-demo.mp4"))
    parser.add_argument("--stills", default=None, help="comma-separated seconds; writes PNGs next to --out")
    args = parser.parse_args()
    if args.stills:
        out = Path(args.out)
        for chunk in args.stills.split(","):
            t = float(chunk)
            p = out.with_name(f"{out.stem}-{t:05.1f}.png")
            frame_at(t).save(p)
            print(p)
        return
    out = Path(args.out)
    print(f"rendering {DURATION:.1f}s to {out}", file=sys.stderr)
    render(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
