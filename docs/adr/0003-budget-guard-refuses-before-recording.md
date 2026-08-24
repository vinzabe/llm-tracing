# 3. The budget guard refuses BEFORE recording, and records nothing

Date: 2026-08-24
Status: Accepted

## Context
An agent loop that retries can burn a month's budget in minutes. A guard that
reports overspend after the fact is an accounting feature, not a control.

## Decision
`Tracer.record` computes the call's cost, checks it against the remaining budget,
and raises `BudgetExceeded` *before* appending the span. The tracer's state is
unchanged on refusal.

## Consequences
- The caller gets an exception it can act on (stop the loop), and the tracer's
  totals never include a call that was refused — so the guard is idempotent and the
  accounting stays truthful. Tested by `test_budget_guard_blocks_overspend`
  (asserts `spans == []` after refusal).
- The guard bounds *recorded* spend, which matches real spend only if every call is
  traced. Untraced calls are invisible to it — documented as a limitation.
- Pricing is a data table, so a rate change never touches accounting logic.
