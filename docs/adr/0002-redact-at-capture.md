# 2. Redact at capture, not in the pipeline

Date: 2026-08-24
Status: Accepted

## Context
Every LLM tracing setup faces the same question: where do you scrub sensitive data?
The convenient answer is "downstream" — log raw, filter in the ingest pipeline. But
by then the raw prompt has been written to a local buffer, shipped over the wire,
and possibly stored by a vendor. Redaction that happens after persistence has not
prevented the spill; it has only cleaned the copy you control.

## Options considered
- **A. Redact in the log pipeline / vendor side.** Rejected: the raw data has
  already been persisted and transmitted. This is the common design and the reason
  observability stacks become PII inventories.
- **B. Redact in a Span post-processing step.** Better, but an unredacted Span
  exists in memory and any code path that exports before post-processing leaks.
- **C. Redact inside the constructor path (chosen):** `Tracer.record` scrubs
  prompt/completion and only then builds the `Span`.

## Decision
`Span` is only ever constructed by `Tracer.record`, which redacts first. The Span's
`prompt`/`completion` fields are documented as already-redacted, and the span
carries a `redactions` tally of what was removed.

## Consequences
- No code path stores or exports an unredacted span — asserted directly by
  `test_span_is_redacted_before_storage`, which checks both the returned object and
  the stored copy.
- Traces stay debuggable: labelled placeholders show that a prompt contained an
  email without retaining it.
- The redaction tally becomes a useful security metric in its own right ("users
  pasted 37 emails and 1 GitHub PAT into prompts this hour").
- Cost: redaction is regex-based and therefore incomplete (see the threat model).
  It reduces exposure substantially; it is not a guarantee.
