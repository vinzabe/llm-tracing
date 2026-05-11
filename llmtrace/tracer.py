"""Thin wrapper around OpenTelemetry's tracer + in-memory exporter.

Exposes a `TraceSpan` dataclass that captures the most useful attributes
for an LLM call:

  - input / output text (truncated to keep span size sane)
  - model / temperature / max_tokens
  - latency_ms / token counts
  - safety findings (pii_count / drift_distance / hallucination_rate)
  - status code (ok / error / safety_violation)

Attribute names try to follow the *OpenInference / OTel GenAI* convention
where applicable.
"""
from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Iterator


# Lazy OTel imports so the module can be loaded in minimal environments
def _otel_imports():
    from opentelemetry import trace  # type: ignore
    from opentelemetry.sdk.trace import TracerProvider  # type: ignore
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # type: ignore
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # type: ignore
        InMemorySpanExporter,
    )
    return trace, TracerProvider, SimpleSpanProcessor, InMemorySpanExporter


_MAX_ATTR_LEN = 4096


def _truncate(s: str | None, n: int = _MAX_ATTR_LEN) -> str:
    if s is None:
        return ""
    return s if len(s) <= n else s[:n] + f"...(+{len(s) - n}B)"


@dataclass
class TraceSpan:
    name: str
    input: str = ""
    output: str = ""
    model: str = ""
    temperature: float = 0.0
    max_tokens: int = 0
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    pii_count: int = 0
    drift_distance: float = 0.0
    hallucination_rate: float = 0.0
    status: str = "ok"      # "ok" | "error" | "safety_violation"
    error: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)

    def as_otel_attrs(self) -> dict[str, Any]:
        d = {
            "gen_ai.operation.name": "chat",
            "gen_ai.system": "llmtrace",
            "gen_ai.request.model": self.model,
            "gen_ai.request.temperature": self.temperature,
            "gen_ai.request.max_tokens": self.max_tokens,
            "gen_ai.usage.input_tokens": self.input_tokens,
            "gen_ai.usage.output_tokens": self.output_tokens,
            "llmtrace.latency_ms": self.latency_ms,
            "llmtrace.input": _truncate(self.input),
            "llmtrace.output": _truncate(self.output),
            "llmtrace.pii_count": self.pii_count,
            "llmtrace.drift_distance": self.drift_distance,
            "llmtrace.hallucination_rate": self.hallucination_rate,
            "llmtrace.status": self.status,
        }
        if self.error:
            d["llmtrace.error"] = self.error
        d.update(self.attributes)
        return d


class LLMTracer:
    """Thin façade over an OTel TracerProvider with an in-memory exporter.

    Use a fresh `LLMTracer()` per test (or per long-lived service) to keep
    the exporter buffer scoped.
    """
    def __init__(self, service_name: str = "llmtrace") -> None:
        trace, TracerProvider, SimpleSpanProcessor, InMemorySpanExporter = _otel_imports()
        self.service_name = service_name
        self._provider = TracerProvider()
        self._exporter = InMemorySpanExporter()
        self._provider.add_span_processor(SimpleSpanProcessor(self._exporter))
        self._tracer = self._provider.get_tracer(service_name)
        self._records: list[TraceSpan] = []

    @contextlib.contextmanager
    def span(self, ts: TraceSpan) -> Iterator[TraceSpan]:
        start = time.perf_counter()
        with self._tracer.start_as_current_span(ts.name) as sp:
            try:
                yield ts
                ts.latency_ms = (time.perf_counter() - start) * 1000.0
                for k, v in ts.as_otel_attrs().items():
                    sp.set_attribute(k, v)
            except Exception as exc:
                ts.status = "error"
                ts.error = f"{type(exc).__name__}: {exc}"
                ts.latency_ms = (time.perf_counter() - start) * 1000.0
                for k, v in ts.as_otel_attrs().items():
                    sp.set_attribute(k, v)
                raise
            finally:
                self._records.append(ts)

    def records(self) -> list[TraceSpan]:
        return list(self._records)

    def exported(self) -> list[dict[str, Any]]:
        """Return exported OTel spans as plain dicts (helpful for tests)."""
        out = []
        for sp in self._exporter.get_finished_spans():
            out.append({
                "name": sp.name,
                "attributes": dict(sp.attributes or {}),
                "status": sp.status.status_code.name if sp.status else "UNSET",
            })
        return out

    def shutdown(self) -> None:
        self._provider.shutdown()
