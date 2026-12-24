# ShortsPacker — a product-shorts agent, traced with Sentry Agent Tracing

A small agent that writes 15–22 second vertical product-video scripts: hook, two
beats, CTA, on-screen caption. It reads a listing, reads a few buyer reviews,
asks for beat timings, writes the script, then checks its own draft against the
claims the listing must not make.

It exists to answer one question: **where did the time and the tokens go?**
The harness ships in two versions, v1 and v2, and the only difference between
them is what the harness does around each tool call. The prompt, the model, the
tools and the tasks are identical. Run both against the same tasks and read the
traces.

```
invoke_agent ShortsPacker          gen_ai.invoke_agent
├── chat qwen3:8b                  gen_ai.chat          input/output tokens
├── execute_tool fetch_product     gen_ai.execute_tool  arguments + result
├── chat qwen3:8b
├── execute_tool timing_plan
└── ...                            one run = one trace = one conversation
```

## Results at a glance

From the 30-run benchmark on 2026-12-18 (`gemini-3.5-flash`, v1 vs v2, 5 briefs × 2 harness versions × 3 repeats):

- Input tokens per run (p50): 9,835 -> 6,385 (-35.1%)
- Tool result chars per run (p50): 4,224 -> 1,134 (-73.2%)
- p95 latency: 25,966.0 -> 20,593.4 ms (-20.7%)
- p50 latency: 17,704.9 -> 16,927.1 ms (-4.4%)
- Cost per run (p50): $0.017204 -> $0.012299 (-28.5%)
- All 30 runs ended with a final script. Full table and sources below.

The technical write-up with the span tree, code and SDK notes is at
<https://kimchanghee.github.io/writing/llm-agent-tracing-benchmark.html>.

## What the 2026-12-18 run measured

30 runs (5 briefs × 2 harness versions × 3 repeats) against `gemini-3.5-flash`
through Google's OpenAI-compatible endpoint, every span sent to the Sentry
project `shorts-packer`. Raw records are in `results/runs-final.jsonl`, the table
is `results/summary-final.md`, and the screenshots are in `screenshots/`.

| Metric | v1 (0.1.0) | v2 (0.2.0) | Change |
| --- | --- | --- | --- |
| Latency p50 (ms) | 17,704.9 | 16,927.1 | -4.4% |
| Latency p95 (ms) | 25,966.0 | 20,593.4 | -20.7% |
| Model calls per run (p50) | 5 | 5 | +0.0% |
| Tool calls per run (p50) | 4 | 4 | +0.0% |
| Duplicate / broken / repaired / cache-hit (total) | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | — |
| Tool result chars per run (p50) | 4,224 | 1,134 | -73.2% |
| Input tokens per run (p50) | 9,835 | 6,385 | -35.1% |
| Output tokens per run (p50) | 273 | 272 | -0.4% |
| Cost per run, USD (p50) | $0.017204 | $0.012299 | -28.5% |

All 30 runs ended with a final script. With this model the v2 guard rails
(duplicate cache, `"18s"` repair, tool budget) never fired: the model followed
the tool schema on every call. The difference the traces do show is the payload —
v1 put the whole 3.46 kB listing into the conversation and paid for it on every
following turn; v2 projected it to 477 bytes.

## What differs between v1 and v2

| | v1 (`0.1.0`) | v2 (`0.2.0`) |
| --- | --- | --- |
| Tool result | the whole listing row (~3.4 KB) | a projection (~0.5 KB) |
| Repeated identical call | executed again, paid for again | answered from a per-run cache, in its own span |
| `"18s"` instead of `18` | reaches the tool, fails, error payload returned, span stays **green** | repaired to `18`, span marked `harness.tool.arguments_repaired` |
| Tool failure | a one-line `{"ok": false}` body the model can only guess about | red span with `error.type`, structured error body, no silent retry |
| Loop guard | none | a tool that failed twice is refused for the rest of the run |
| Turn cap | 12 | 10 |

## Run it

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 1) point at a model
export LLM_BASE_URL=http://localhost:11434/v1     # Ollama, vLLM, LM Studio, OpenAI...
export LLM_MODEL=qwen3:8b
export SENTRY_DSN=https://<key>@o<org>.ingest.sentry.io/<project>
# export LLM_MAX_TOKENS=4096       # Gemini 3.x thinking tokens count against max_tokens;
#                                  # 900 truncates the final answer (finish_reason=length, empty content)
# export LLM_MAX_TOKENS_FIELD=max_completion_tokens   # needed for Azure OpenAI gpt-5.x deployments

# 2) one run, printed
python run_demo.py --task t1 --mode v2

# 3) before/after
python bench.py --tasks all --modes v1,v2 --repeats 3
```

`bench.py` refuses to start without `SENTRY_DSN` (use `--no-sentry` for a dry
run), because a bench whose traces never arrive is a bench that cannot back a
blog post. It writes:

- `results/runs-<timestamp>.jsonl` — one record per run, the raw numbers
- `results/summary-<timestamp>.md` — the table, computed from those records

## Check the instrumentation without a Sentry account

```bash
python verify_trace.py
```

Runs one task per version against the stub model, captures the envelopes the SDK
would have sent into `results/trace-dump.jsonl`, and asserts the span shape:
`invoke_agent` segment, `chat` spans with token usage, `execute_tool` spans,
`gen_ai.conversation.id` on every gen_ai span, a v1 tool span that returned an
error while staying green, and in v2 the red span, the repaired argument and the
cache hit. This proves the wiring, nothing about model quality.

```bash
python tests/test_pipeline.py     # same harness, no network, plain asserts
```

## Where this shows up in Sentry

- **Dashboards → AI Agents → Overview** — runs, model calls, tokens, estimated
  cost, tool usage per tool name.
- **AI Spans** on a trace — the waterfall, filtered to agent/model/tool spans.
- **Conversations** — one turn-by-turn replay per `conversation_id`; this is
  where a repeated tool call is obvious as a staircase.
- **Explore → Traces** — the HTTP span of each model call sits under its `chat`
  span, so network time can be told apart from model time.

Each run sets `environment = <model name>` and `release = shorts-packer@0.1.0`
or `@0.2.0`, so the two versions can be filtered side by side instead of
compared across two screenshots taken on different days.

## Gotchas found while building this (worth writing down)

1. **`start_transaction` is gone in sentry-sdk 3.x.** A root `start_span` with
   `sentry.op="gen_ai.invoke_agent"` becomes the segment; children nest under it.
2. **`send_default_pii` is rejected in 3.1.0**, not just deprecated. Model
   input/output is controlled by `data_collection={"gen_ai": {...}}`; 2.x needs
   the old flag, hence the try/except in `tracing.init_sentry`.
3. **Every run shared one trace until `sentry_sdk.new_trace()` was called.**
   A long-lived process keeps the previous propagation context, so run N becomes
   another segment of run 1's trace and the Agents overview counts one run.
4. **`chat` must close before `execute_tool` starts**, or tool time is billed to
   model latency in the dashboard.
5. **Short CLI runs exit before the transport drains.** `sentry_sdk.flush()` at
   the end, or half the spans never arrive.
6. **`chat` spans carry the token totals; the root carries the sum.** Without
   the root totals, per-run cost in the overview is the sum of calls but the
   conversation row shows nothing.
7. **Model strings decide whether Sentry can price the run.** The Agents
   overview estimates cost from the model identifier it knows; a local model
   shows no cost, which is correct but needs one sentence of explanation in the
   post.
8. **Gemini 3.x through its OpenAI-compatible endpoint requires the thought
   signature back.** The `tool_calls` it returns carry
   `extra_content.google.thought_signature`; drop it when you append the
   assistant message and the next turn fails with HTTP 400 "Function call is
   missing a thought_signature". `providers.py` keeps `extra_content` and
   `agent.py` echoes it.
9. **Gemini 3.x thinking tokens count against `max_tokens`.** With the default
   900 the model spent ~860 on thinking and returned `finish_reason: length`
   with `content: null` — an "empty" final script on most runs. Run it with
   `LLM_MAX_TOKENS=4096`.
10. **Release and environment are read once at `sdk.init`.** A bench that runs
    both versions in one process lands in one release unless you set
    `sentry_sdk.get_isolation_scope().set_attribute("sentry.release", ...)` and
    `("sentry.environment", model)` per run — that is `tracing.set_run_context`.
    Without it `release:shorts-packer@0.1.0` is not a filter you can use.
11. **Azure OpenAI gpt-5.x deployments reject `max_tokens`.** Set
    `LLM_MAX_TOKENS_FIELD=max_completion_tokens`.

## Files

```
shorts_agent/
  agent.py        the loop; v1/v2 differences are flags, not forks
  tracing.py      manual gen_ai spans, conversation id, scrubbing, flush
  providers.py    OpenAI-compatible chat client on the stdlib
  tools.py        fetch_product / get_review_sample / timing_plan / check_claims
  metrics.py      one run's numbers, aggregation
  report.py       runs.jsonl -> markdown table (n/a instead of guessing)
data/
  catalog.json    5 listings, shaped like a real payload
  tasks.json      5 briefs
tests/
  stub_llm.py     fixed tool-call sequence, for tests only (not a model)
  test_pipeline.py
results/
  runs-final.jsonl      the 30 real runs behind the numbers (2026-12-18)
  summary-final.md      the before/after table computed from those records
screenshots/            Sentry screenshots from the same project
demo/
  record_demo.py        run one task, print + timestamp every step
  render_video.py       timeline + results + screenshots -> MP4
  capture-t1-v1.jsonl   the live runs used in the video, as recorded
  capture-t1-v2.jsonl
docs/                   the player page and the MP4 (GitHub Pages)
```

## The 70-second demo

[**Watch it**](https://cdn.jsdelivr.net/gh/Kimchanghee/shorts-packer-agent@main/docs/shorts-packer-demo.mp4)
— MP4, 1920×1080, 70 s, no audio, 2.4 MB (a 1.2 MB 720p cut is in the same
folder, and it is the one that plays inline in the
dev.to write-up). It shows a live v1 run in the terminal, the same brief's trace
in Sentry, the v2 trace, and the 30-run table — nothing redrawn, nothing staged.

`docs/index.html` is a small player page for the file if you want to serve it
from GitHub Pages (Settings → Pages → branch `main`, folder `/docs`); this repo
ships the assets either way.

The video is generated from the artifacts in this repo, so it can be rebuilt:

```bash
# 1) record one real run as a timeline (needs a model; tracing off by default)
python demo/record_demo.py --task t1 --mode v1
# 2) render the video from that timeline + results/ + screenshots/
python demo/render_video.py --out demo/shorts-packer-demo.mp4
```

`demo/record_demo.py` prints one line per model call and per tool call as it
happens and writes `demo/capture-<task>-<mode>.jsonl` with the second each line
landed. `demo/render_video.py` replays that timeline at 1×, and reads the medians
straight out of `results/summary-final.md`, so the numbers on screen cannot drift
from the numbers in the table.

## What this repo deliberately does not contain

No screenshots and no numbers from a model that was not run. Any figure in the
post has to come from `results/runs-*.jsonl` produced by a real endpoint, and
any image has to come from the Sentry project those runs went to.

## License

MIT. See [LICENSE](LICENSE).
