"""LLM tracing & QA pipeline.

Wraps an LLM call with:

  * **OpenTelemetry spans** carrying input / output / latency / token counts.
  * A **semantic-drift detector** that compares each turn's embedding to a
    rolling baseline (sentence-transformers if available; lexical-fallback
    Jaccard otherwise).
  * A **hallucination detector** that flags answers whose claims have no
    support in a supplied context (retrieved passages).
  * A **PII detector** built on top of `presidio-analyzer` with a regex
    fallback for environments where presidio cannot load a model.

Span attributes follow the *OpenInference / OTel GenAI* convention where
possible so existing dashboards (Langfuse, Phoenix, Honeycomb) can ingest
them.
"""
from .pii import PIIDetector, PIIFinding
from .drift import DriftDetector, DriftResult
from .hallucination import HallucinationDetector, HallucinationResult
from .tracer import LLMTracer, TraceSpan
from .pipeline import TracedLLM, TracedTurn

__all__ = [
    "PIIDetector",
    "PIIFinding",
    "DriftDetector",
    "DriftResult",
    "HallucinationDetector",
    "HallucinationResult",
    "LLMTracer",
    "TraceSpan",
    "TracedLLM",
    "TracedTurn",
]
