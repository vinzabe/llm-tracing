# llm-tracing

Production observability and safety pipeline for LLM applications:

- **OpenTelemetry tracing** (`gen_ai.*` + `llmtrace.*` span attributes, in-memory exporter for tests, pluggable for OTLP)
- **PII detection** (Microsoft Presidio with regex fallback)
- **Conversation drift** (sentence-transformers cosine vs lexical 4-gram Jaccard fallback)
- **Hallucination scoring** (per-claim grounding vs context, with optional embedding boost)
- **Composable pipeline** (`TracedLLM`) that wraps any `generate_fn` and emits one span per call

## Install

```
pip install -r requirements.txt
```

## Quickstart

```python
from llmtrace import (
    LLMTracer, TracedLLM, PIIDetector,
    DriftDetector, HallucinationDetector,
)

def generate(prompt: str) -> str:
    return my_llm_client.complete(prompt)

llm = TracedLLM(
    generate_fn=generate,
    model="gpt-4o-mini",
    tracer=LLMTracer(service_name="my-app"),
    pii_detector=PIIDetector(use_presidio=True),
    drift_detector=DriftDetector(threshold=0.55),
    hallucination_detector=HallucinationDetector(),
)

turn = llm.run(
    "How tall is the Eiffel Tower?",
    context="The Eiffel Tower in Paris is 330 meters tall.",
)
print(turn.to_dict())
```

`turn` contains the response, PII findings, drift score, hallucination rate,
latency, and the OTel span attributes. The `LLMTracer` keeps an in-memory
exporter you can query via `tracer.exported()`.

## CLI

Replay a JSONL of recorded prompts/responses through the safety pipeline:

```
python -m llmtrace.cli replay turns.jsonl -o report.json --hallucination --drift
```

Each line in `turns.jsonl` should be `{"prompt": ..., "response": ..., "context": ..., "model": ...}`.

## Tests

```
pytest tests/
LLM_LIVE=1 pytest tests/test_llmtrace.py::TestLLMLive   # against real endpoint
```

## License

MIT
