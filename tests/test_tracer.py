"""The core guarantee: a stored span is already redacted."""
import pytest

from llmtrace.tracer import BudgetExceeded, Tracer


def _record(t, **kw):
    base = dict(trace_id="t1", model="small", prompt="hello",
                completion="hi", input_tokens=10, output_tokens=5,
                latency_ms=100.0)
    base.update(kw)
    return t.record(**base)


def test_span_is_redacted_before_storage():
    t = Tracer()
    span = _record(t, prompt="my email is alice@example.com",
                   completion="ok alice@example.com")
    # the SPAN object itself must never contain the raw value
    assert "alice@example.com" not in span.prompt
    assert "alice@example.com" not in span.completion
    # and neither must the stored copy
    assert "alice@example.com" not in t.spans[0].prompt


def test_redactions_recorded_on_span():
    t = Tracer()
    span = _record(t, prompt="a@b.com", completion="c@d.com")
    assert span.had_redactions
    assert dict(span.redactions)["EMAIL"] == 2   # merged from both fields


def test_cost_accounting():
    t = Tracer()
    _record(t, model="medium", input_tokens=1_000_000, output_tokens=0)
    assert abs(t.total_cost() - 3.0) < 1e-9


def test_by_model_aggregation():
    t = Tracer()
    _record(t, model="small")
    _record(t, model="small", error="timeout")
    _record(t, model="large")
    agg = t.by_model()
    assert agg["small"]["calls"] == 2 and agg["small"]["errors"] == 1
    assert agg["large"]["calls"] == 1


def test_budget_guard_blocks_overspend():
    t = Tracer(budget_usd=0.001)
    with pytest.raises(BudgetExceeded):
        _record(t, model="large", input_tokens=1_000_000, output_tokens=1_000_000)
    assert t.spans == []   # nothing recorded when the budget would break


def test_budget_allows_within_limit():
    t = Tracer(budget_usd=100.0)
    _record(t, model="medium", input_tokens=1000, output_tokens=1000)
    assert len(t.spans) == 1


def test_latency_percentiles():
    t = Tracer()
    for ms in (10, 20, 30, 40, 100):
        _record(t, latency_ms=float(ms))
    assert t.latency_percentile(50) in (20.0, 30.0)
    assert t.latency_percentile(100) == 100.0


def test_percentile_validation():
    t = Tracer()
    _record(t)
    with pytest.raises(ValueError):
        t.latency_percentile(0)


def test_redaction_summary_across_spans():
    t = Tracer()
    _record(t, prompt="a@b.com")
    _record(t, prompt="AKIAIOSFODNN7EXAMPLE")
    s = t.redaction_summary()
    assert s["EMAIL"] == 1 and s["AWS_KEY"] == 1


def test_total_tokens():
    t = Tracer()
    _record(t, input_tokens=10, output_tokens=5)
    _record(t, input_tokens=1, output_tokens=2)
    assert t.total_tokens() == 18
