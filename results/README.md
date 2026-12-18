# results/

- `runs-final.jsonl` — the 30 real runs behind the post (5 briefs × v1/v2 × 3
  repeats, `gemini-3.5-flash`, 2026-12-18). One JSON record per run: tokens,
  latency, tool-call counters, trace id, conversation id.
- `summary-final.md` — the before/after table computed from `runs-final.jsonl`
  by `shorts_agent/report.py`.
- `trace-dump.jsonl` (generated, not committed) — from `python verify_trace.py`:
  the envelopes the SDK would have posted, captured locally against the **stub
  model**. It is evidence that the instrumentation emits the right spans; it is
  not evidence about a model.

Real bench runs write here as `runs-<timestamp>.jsonl` and
`summary-<timestamp>.md` (gitignored). Every number in the post comes from the
records in `runs-final.jsonl`, and every screenshot in `screenshots/` comes from
the Sentry project those runs were sent to.
