# Threat model & scope

## What this is
An observability library for LLM calls that redacts sensitive data at capture time
and does per-model cost/latency accounting with a budget guard.

## The privacy property
**No unredacted span is ever stored or exported.** Redaction runs inside the only
constructor path (`Tracer.record`), before the `Span` exists. This is asserted by
test, not convention.

## Trust boundaries & limits
- **Redaction is regex-based and therefore incomplete.** It catches the
  high-frequency leaks (email, card, SSN, phone, AWS/GitHub/Bearer tokens, PEM
  headers). It will miss: novel secret formats, PII with no lexical signature
  (a name, an address), values split across tokens, and non-Latin-script PII.
  **Treat it as substantial risk reduction, not a compliance guarantee.**
- **Free-text names/addresses are NOT redacted.** There is no reliable regex for
  "is this a person's name"; claiming otherwise would be worse than being explicit.
  If your prompts routinely contain unstructured PII, pair this with a classifier
  or do not persist prompt text at all (record only the redaction tally).
- **The budget guard bounds recorded spend.** Calls that bypass the tracer are
  invisible to it. It is a loop-stopper, not a hard financial control.
- **Pricing is illustrative data.** Supply your own rates; wrong rates give wrong
  cost figures (they do not affect redaction).

## Non-goals
- Being a full APM/OTel backend — this is capture, aggregation, and a guard; export
  to your backend is a thin integration on top.
- PII classification beyond pattern matching.
- Guaranteeing regulatory compliance.

## Reporting
A common secret/PII format the redactor misses is the most valuable bug here —
report to **gabejar@usa.com** with a **synthetic** example (never a real secret).
