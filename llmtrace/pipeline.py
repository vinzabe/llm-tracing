"""Convenience pipeline: wrap any LLM callable with tracing + safety checks."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .drift import DriftDetector, DriftResult
from .hallucination import HallucinationDetector, HallucinationResult
from .pii import PIIDetector, PIIFinding
from .tracer import LLMTracer, TraceSpan


@dataclass
class TracedTurn:
    prompt: str
    response: str
    model: str
    latency_ms: float
    pii_findings: list[PIIFinding] = field(default_factory=list)
    drift: DriftResult | None = None
    hallucination: HallucinationResult | None = None
    error: str = ""
    span_attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "response": self.response,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "pii_findings": [f.to_dict() for f in self.pii_findings],
            "drift": self.drift.to_dict() if self.drift else None,
            "hallucination": self.hallucination.to_dict() if self.hallucination else None,
            "error": self.error,
            "span_attrs": self.span_attrs,
        }


class TracedLLM:
    def __init__(
        self,
        *,
        generate_fn: Callable[[str], str],
        model: str = "unknown",
        tracer: LLMTracer | None = None,
        pii_detector: PIIDetector | None = None,
        drift_detector: DriftDetector | None = None,
        hallucination_detector: HallucinationDetector | None = None,
    ) -> None:
        self.generate_fn = generate_fn
        self.model = model
        self.tracer = tracer or LLMTracer()
        self.pii_detector = pii_detector or PIIDetector(use_presidio=False)
        self.drift_detector = drift_detector
        self.hallucination_detector = hallucination_detector

    def run(self, prompt: str, *,
            context: Sequence[str] | str | None = None,
            temperature: float = 0.0,
            max_tokens: int = 512) -> TracedTurn:
        ts = TraceSpan(
            name="llm.call",
            input=prompt,
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        turn = TracedTurn(prompt=prompt, response="", model=self.model, latency_ms=0.0)
        start = time.perf_counter()
        with self.tracer.span(ts) as span:
            try:
                resp = self.generate_fn(prompt)
            except Exception as exc:
                turn.error = f"{type(exc).__name__}: {exc}"
                span.status = "error"
                span.error = turn.error
                raise
            span.output = resp
            turn.response = resp

            # PII detection
            pii = self.pii_detector.detect(resp)
            turn.pii_findings = pii
            span.pii_count = len(pii)
            if pii:
                span.attributes["llmtrace.pii_entities"] = ",".join(
                    sorted({p.entity_type for p in pii})
                )

            # Drift
            if self.drift_detector is not None:
                d = self.drift_detector.update(resp)
                turn.drift = d
                span.drift_distance = d.distance
                if d.drifted:
                    span.attributes["llmtrace.drift"] = True

            # Hallucination
            if self.hallucination_detector is not None and context is not None:
                hr = self.hallucination_detector.evaluate(resp, context)
                turn.hallucination = hr
                span.hallucination_rate = hr.hallucination_rate

            if (pii or
                (turn.drift and turn.drift.drifted) or
                (turn.hallucination and turn.hallucination.hallucination_rate >= 0.5)):
                span.status = "safety_violation"
        turn.latency_ms = (time.perf_counter() - start) * 1000.0
        turn.span_attrs = dict(span.as_otel_attrs())
        return turn
