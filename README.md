# llm-tracing

**LLM observability that doesn't become your biggest PII spill — redaction happens at capture time, before a span is ever stored.**

Tracing LLM calls means recording prompts, and prompts contain whatever your users typed: names, emails, card numbers, an API key someone pasted by mistake. The standard approach — log everything, redact downstream — means the raw data already landed in your log store, your backups, and your vendor's systems. Redacting *later* is redacting *too late*.

`llmtrace` redacts inside `Tracer.record`, before the `Span` object exists. **There is no code path that stores an unredacted span**, so raw PII cannot reach a sink even if a sink is misconfigured.

```
$ llmtrace replay calls.jsonl
412 calls  $1.284300  1893204 tokens
  latency p50=840ms p95=3120ms
  redacted at capture: {'EMAIL': 37, 'CARD': 2, 'GITHUB_PAT': 1}
  small    calls=380 tokens=1502044 cost=$0.912100 errors=3
  large    calls=32  tokens=391160  cost=$0.372200 errors=0
```

That `GITHUB_PAT: 1` is a user who pasted a token into a prompt. It's counted, and it never touched disk.

## What it catches at capture

Emails · payment cards · SSNs · phone numbers · AWS access keys · GitHub PATs · `Bearer` tokens · PEM private-key headers

Each becomes a labelled placeholder (`[EMAIL_REDACTED]`), so a trace stays debuggable — you can see *that* a prompt contained an email — without retaining the value. Counts are recorded per span and aggregated, giving you a real metric for "how often are secrets landing in prompts?"

## The boring part, done properly

- **Per-model cost accounting.** Token counts × a pricing table (data, not logic — swap in your own rates), aggregated by model with call/token/cost/error breakdowns.
- **A budget guard.** `Tracer(budget_usd=...)` raises `BudgetExceeded` *before* recording a call that would cross the limit — and records nothing, so a runaway agent loop stops instead of quietly burning money.
- **Latency percentiles.** p50/p95 across spans, because the mean hides the tail that users actually feel.

## Quickstart (60 seconds)

```bash
git clone https://github.com/vinzabe/llm-tracing && cd llm-tracing
python -m pip install -e ".[dev]"

llmtrace replay calls.jsonl                  # cost, latency, redaction summary
llmtrace replay calls.jsonl --budget 5.00    # exit 2 if spend would exceed
llmtrace redact "reach me at alice@corp.com" # see what capture would store
```

Library use:

```python
from llmtrace.tracer import Tracer
tracer = Tracer(budget_usd=10.0)
span = tracer.record(trace_id="t1", model="medium", prompt=user_prompt,
                     completion=reply, input_tokens=n_in, output_tokens=n_out,
                     latency_ms=elapsed)
# span.prompt is ALREADY redacted; span.redactions says what was removed
```

Exit codes for `replay`: `0` fine, `2` budget guard tripped, `1` error.

## Development

```bash
python -m pip install -e ".[dev]"
pytest --cov=llmtrace       # 30 tests, ~96% coverage (redaction + tracer at 100%)
mypy --strict src/llmtrace  # clean
ruff check src tests        # clean
```

## License

MIT © vinzabe
