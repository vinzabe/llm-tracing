"""Spans and the tracer.

The critical design point: `Span` is constructed through `Tracer.record`, which
redacts prompt/completion BEFORE the span exists. There is no code path that
stores an unredacted span, so raw PII cannot reach a sink even if a sink is
misconfigured.
"""
from __future__ import annotations

import dataclasses

from .pricing import cost_of
from .redaction import redact


class BudgetExceeded(RuntimeError):
    """Raised when a recorded call would push spend past the configured budget."""


@dataclasses.dataclass(frozen=True, slots=True)
class Span:
    trace_id: str
    model: str
    prompt: str               # ALREADY redacted
    completion: str           # ALREADY redacted
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    redactions: tuple[tuple[str, int], ...]
    error: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def had_redactions(self) -> bool:
        return bool(self.redactions)


@dataclasses.dataclass(slots=True)
class Tracer:
    budget_usd: float | None = None
    spans: list[Span] = dataclasses.field(default_factory=list)

    def record(self, *, trace_id: str, model: str, prompt: str,
               completion: str, input_tokens: int, output_tokens: int,
               latency_ms: float, error: str = "") -> Span:
        """Redact, price, budget-check, then store. Redaction happens first."""
        p = redact(prompt)
        c = redact(completion)
        merged: dict[str, int] = dict(p.counts)
        for label, n in c.counts:
            merged[label] = merged.get(label, 0) + n

        cost = cost_of(model, input_tokens, output_tokens)
        if self.budget_usd is not None and self.total_cost() + cost > self.budget_usd:
            raise BudgetExceeded(
                f"recording this call would reach ${self.total_cost() + cost:.4f}, "
                f"over the ${self.budget_usd:.4f} budget")

        span = Span(trace_id=trace_id, model=model, prompt=p.text,
                    completion=c.text, input_tokens=input_tokens,
                    output_tokens=output_tokens, latency_ms=latency_ms,
                    cost_usd=cost, redactions=tuple(sorted(merged.items())),
                    error=error)
        self.spans.append(span)
        return span

    # -- aggregates ----------------------------------------------------------
    def total_cost(self) -> float:
        return round(sum(s.cost_usd for s in self.spans), 6)

    def total_tokens(self) -> int:
        return sum(s.total_tokens for s in self.spans)

    def by_model(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for s in self.spans:
            d = out.setdefault(s.model, {"calls": 0, "tokens": 0, "cost_usd": 0.0,
                                         "errors": 0})
            d["calls"] += 1
            d["tokens"] += s.total_tokens
            d["cost_usd"] = round(d["cost_usd"] + s.cost_usd, 6)
            if s.error:
                d["errors"] += 1
        return out

    def latency_percentile(self, p: float) -> float:
        if not self.spans:
            return 0.0
        if not 0 < p <= 100:
            raise ValueError("percentile must be in (0, 100]")
        vals = sorted(s.latency_ms for s in self.spans)
        idx = min(len(vals) - 1, int(round(p / 100 * len(vals) + 0.5)) - 1)
        return vals[max(0, idx)]

    def redaction_summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.spans:
            for label, n in s.redactions:
                out[label] = out.get(label, 0) + n
        return out
