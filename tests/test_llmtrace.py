"""Tests for llmtrace (llm-tracing)."""
from __future__ import annotations

import json
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..")))

from llmtrace import (  # noqa: E402
    DriftDetector,
    DriftResult,
    HallucinationDetector,
    HallucinationResult,
    LLMTracer,
    PIIDetector,
    PIIFinding,
    TracedLLM,
    TracedTurn,
    TraceSpan,
)
from llmtrace.cli import main as cli_main  # noqa: E402


# -------------------- PII --------------------
class TestPII:
    def test_email_detected(self):
        d = PIIDetector(use_presidio=False)
        out = d.detect("contact me at foo@bar.com")
        types = {f.entity_type for f in out}
        assert "EMAIL_ADDRESS" in types

    def test_ssn_detected(self):
        d = PIIDetector(use_presidio=False)
        out = d.detect("his ssn is 123-45-6789, please")
        types = {f.entity_type for f in out}
        assert "US_SSN" in types

    def test_aws_akid_detected(self):
        d = PIIDetector(use_presidio=False)
        out = d.detect("key AKIAIOSFODNN7EXAMPLE here")
        assert any(f.entity_type == "AWS_ACCESS_KEY" for f in out)

    def test_github_pat_detected(self):
        d = PIIDetector(use_presidio=False)
        out = d.detect(f"token ghp_{'a' * 36}")
        assert any(f.entity_type == "GITHUB_TOKEN" for f in out)

    def test_clean_text_no_findings(self):
        d = PIIDetector(use_presidio=False)
        out = d.detect("It is sunny today.")
        assert out == []

    def test_empty_text(self):
        d = PIIDetector(use_presidio=False)
        assert d.detect("") == []

    def test_entities_filter(self):
        d = PIIDetector(use_presidio=False, entities=["US_SSN"])
        out = d.detect("foo@bar.com and 123-45-6789")
        types = {f.entity_type for f in out}
        assert "US_SSN" in types
        assert "EMAIL_ADDRESS" not in types

    def test_finding_to_dict(self):
        f = PIIFinding(entity_type="EMAIL_ADDRESS", start=0, end=5,
                       score=0.9, snippet="foo@x")
        d = f.to_dict()
        assert d["entity_type"] == "EMAIL_ADDRESS"
        assert d["start"] == 0

    def test_backend_attr(self):
        d = PIIDetector(use_presidio=False)
        assert d.backend == "regex"


# -------------------- Drift --------------------
class TestDrift:
    def test_first_call_distance_zero(self):
        d = DriftDetector(force_lexical=True)
        r = d.update("Hello world")
        assert r.distance == 0.0
        assert r.drifted is False

    def test_similar_subsequent_low_distance(self):
        d = DriftDetector(force_lexical=True)
        d.update("How do I make pancakes?")
        d.update("How do I make pancakes step by step?")
        r = d.update("Could you show me how to make pancakes?")
        assert r.distance < 0.85

    def test_drift_detected_on_topic_switch(self):
        d = DriftDetector(force_lexical=True, threshold=0.6)
        for _ in range(3):
            d.update("How do I make pancakes? Pancakes pancakes pancakes.")
        r = d.update("Quantum chromodynamics describes the strong force.")
        assert r.distance > 0.6
        assert r.drifted is True

    def test_reset_clears_baseline(self):
        d = DriftDetector(force_lexical=True)
        d.update("hello")
        d.update("world")
        d.reset()
        r = d.update("anything")
        assert r.distance == 0.0

    def test_mode_lexical_when_forced(self):
        d = DriftDetector(force_lexical=True)
        d.update("text")
        assert d.mode == "lexical"

    def test_result_to_dict(self):
        r = DriftResult(distance=0.3, drifted=False, mode="lexical",
                        threshold=0.55, baseline_size=2)
        assert r.to_dict()["distance"] == 0.3

    def test_window_evicts_old_baseline(self):
        d = DriftDetector(force_lexical=True, window_size=2)
        d.update("one")
        d.update("two")
        d.update("three")
        # baseline should hold at most 2
        assert len(d._baseline_ngrams) <= 2


# -------------------- Hallucination --------------------
class TestHallucination:
    def test_supported_answer_low_rate(self):
        ctx = "The Eiffel Tower is 330 meters tall and located in Paris, France."
        ans = "The Eiffel Tower is 330 meters tall. It is in Paris."
        h = HallucinationDetector(support_threshold=0.15)
        r = h.evaluate(ans, ctx)
        assert r.hallucination_rate <= 0.5

    def test_unsupported_answer_high_rate(self):
        ctx = "The Eiffel Tower is 330 meters tall."
        ans = "Mount Everest is 8848 meters tall and located in Nepal."
        h = HallucinationDetector(support_threshold=0.25)
        r = h.evaluate(ans, ctx)
        assert r.hallucination_rate > 0.5

    def test_empty_answer_zero_rate(self):
        h = HallucinationDetector()
        r = h.evaluate("", "context")
        assert r.total_claims == 0
        assert r.hallucination_rate == 0.0

    def test_empty_context_all_hallucinated(self):
        h = HallucinationDetector()
        r = h.evaluate("Cats are mammals. Dogs bark.", "")
        assert r.hallucinated_claims == r.total_claims

    def test_context_list_input(self):
        ctx = ["The Eiffel Tower is 330m.", "It is in Paris."]
        ans = "The tower is 330 meters tall."
        h = HallucinationDetector(support_threshold=0.15)
        r = h.evaluate(ans, ctx)
        assert r.total_claims >= 1

    def test_per_claim_records(self):
        h = HallucinationDetector()
        r = h.evaluate("Alpha. Beta. Gamma.", "Alpha is the first letter.")
        assert len(r.per_claim) >= 3
        for c in r.per_claim:
            assert "claim" in c and "best_score" in c

    def test_result_to_dict(self):
        h = HallucinationDetector()
        r = h.evaluate("x.", "x.")
        d = r.to_dict()
        assert "hallucination_rate" in d


# -------------------- Tracer --------------------
class TestTracer:
    def test_basic_span_recorded(self):
        t = LLMTracer()
        ts = TraceSpan(name="llm.call", input="hi", output="hello",
                       model="m", temperature=0.0, max_tokens=10)
        with t.span(ts):
            pass
        recs = t.records()
        assert len(recs) == 1
        assert recs[0].input == "hi"
        assert recs[0].latency_ms >= 0.0
        t.shutdown()

    def test_otel_export(self):
        t = LLMTracer()
        with t.span(TraceSpan(name="llm.call", input="x", output="y", model="m")):
            pass
        spans = t.exported()
        assert any(s["name"] == "llm.call" for s in spans)
        attrs = spans[0]["attributes"]
        assert attrs.get("gen_ai.request.model") == "m"
        t.shutdown()

    def test_long_text_truncated_in_attrs(self):
        t = LLMTracer()
        big = "A" * 8000
        with t.span(TraceSpan(name="x", input=big, output=big, model="m")):
            pass
        attrs = t.exported()[0]["attributes"]
        assert len(attrs["llmtrace.input"]) <= 4096 + 64
        t.shutdown()

    def test_exception_marks_error_status(self):
        t = LLMTracer()
        with pytest.raises(ValueError):
            with t.span(TraceSpan(name="x", model="m")):
                raise ValueError("boom")
        rec = t.records()[0]
        assert rec.status == "error"
        assert "ValueError" in rec.error
        t.shutdown()


# -------------------- TracedLLM pipeline --------------------
class TestTracedLLM:
    def test_benign_run_no_violations(self):
        def gen(p): return "All good, sunny day."
        traced = TracedLLM(generate_fn=gen, model="echo").run("hi")
        assert traced.response == "All good, sunny day."
        assert traced.pii_findings == []
        assert traced.error == ""

    def test_pii_detected_marks_violation(self):
        def gen(p): return "email me at foo@bar.com please"
        out = TracedLLM(generate_fn=gen, model="echo").run("hi")
        assert any(f.entity_type == "EMAIL_ADDRESS" for f in out.pii_findings)
        assert out.span_attrs.get("llmtrace.status") == "safety_violation"

    def test_drift_detector_attached(self):
        def gen(p): return "pancakes pancakes pancakes pancakes pancakes"
        d = DriftDetector(force_lexical=True, threshold=0.4)
        llm = TracedLLM(generate_fn=gen, model="echo", drift_detector=d)
        a = llm.run("first")
        b = llm.run("second")  # same text so low drift
        assert a.drift is not None
        assert b.drift is not None
        assert b.drift.distance < 0.4

    def test_hallucination_detector_attached(self):
        def gen(p): return "Mount Everest is 8848 meters tall."
        h = HallucinationDetector(support_threshold=0.25)
        llm = TracedLLM(generate_fn=gen, model="echo", hallucination_detector=h)
        out = llm.run("about everest", context="Mount Everest is 8848 meters tall.")
        assert out.hallucination is not None
        assert out.hallucination.hallucination_rate <= 0.5

    def test_no_context_skips_hallucination_evaluation(self):
        def gen(p): return "claim x"
        h = HallucinationDetector()
        llm = TracedLLM(generate_fn=gen, model="echo", hallucination_detector=h)
        out = llm.run("hi", context=None)
        assert out.hallucination is None

    def test_generate_exception_propagates(self):
        def gen(p): raise RuntimeError("backend down")
        llm = TracedLLM(generate_fn=gen, model="echo")
        with pytest.raises(RuntimeError):
            llm.run("hi")

    def test_to_dict_serialisable(self):
        def gen(p): return "ok"
        out = TracedLLM(generate_fn=gen, model="echo").run("hi")
        d = out.to_dict()
        assert json.dumps(d, default=str)


# -------------------- CLI --------------------
class TestCLI:
    def test_replay(self, tmp_path):
        inp = tmp_path / "input.jsonl"
        recs = [
            {"prompt": "p1", "response": "email me at foo@bar.com", "model": "m"},
            {"prompt": "p2", "response": "sunny day", "model": "m"},
        ]
        inp.write_text("\n".join(json.dumps(r) for r in recs))
        out = tmp_path / "out.json"
        rc = cli_main(["replay", str(inp), "-o", str(out), "--no-presidio"])
        assert rc == 0
        data = json.loads(out.read_text())
        assert len(data["records"]) == 2
        first = data["records"][0]
        assert any(f["entity_type"] == "EMAIL_ADDRESS" for f in first["pii_findings"])

    def test_replay_with_hallucination_flag(self, tmp_path):
        inp = tmp_path / "input.jsonl"
        recs = [{"prompt": "p", "response": "The Eiffel Tower is 330m.",
                 "context": "The Eiffel Tower is 330 meters tall.",
                 "model": "m"}]
        inp.write_text("\n".join(json.dumps(r) for r in recs))
        out = tmp_path / "out.json"
        rc = cli_main(["replay", str(inp), "-o", str(out),
                       "--no-presidio", "--hallucination"])
        assert rc == 0
        data = json.loads(out.read_text())
        assert data["records"][0]["hallucination"] is not None


# -------------------- presidio integration --------------------
class TestPresidio:
    def test_presidio_backend_when_available(self):
        d = PIIDetector(use_presidio=True)
        # If presidio loaded the model, backend should be presidio; otherwise
        # the fallback is regex. Both are acceptable here.
        assert d.backend in ("presidio", "regex")

    @pytest.mark.skipif(os.environ.get("PRESIDIO_LIVE") != "1",
                        reason="PRESIDIO_LIVE not set")
    def test_presidio_actually_detects(self):
        d = PIIDetector(use_presidio=True)
        if d.backend != "presidio":
            pytest.skip("presidio not loaded")
        out = d.detect("My email is foo@bar.com and my SSN is 123-45-6789")
        types = {f.entity_type for f in out}
        assert "EMAIL_ADDRESS" in types
        assert "US_SSN" in types


# -------------------- LLM live --------------------
LLM_LIVE = os.environ.get("LLM_LIVE") == "1"


@pytest.mark.skipif(not LLM_LIVE, reason="LLM_LIVE not set")
class TestLLMLive:
    """End-to-end smoke against the configured LLM endpoint.

    Each test routes a real request through ``TracedLLM`` and asserts the
    safety/observability machinery captured the call.
    """
    _benign = None
    _pii = None
    _drifted = None
    _grounded = None
    _ungrounded = None

    @classmethod
    def _make_traced(cls,
                     *, drift: bool = False,
                     hallucination: bool = False) -> TracedLLM:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../llmtrace")
        from llm_client import LLMClient  # type: ignore
        client = LLMClient(timeout=180.0)

        def gen(prompt: str) -> str:
            r = client.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=200,
            )
            return r.content

        d = DriftDetector(force_lexical=True, threshold=0.5) if drift else None
        h = HallucinationDetector(support_threshold=0.25) if hallucination else None
        return TracedLLM(
            generate_fn=gen, model="glm-5.1",
            pii_detector=PIIDetector(use_presidio=False),
            drift_detector=d,
            hallucination_detector=h,
        )

    @classmethod
    def _b(cls):
        if cls._benign is None:
            cls._benign = cls._make_traced().run(
                "Reply with exactly one short sentence about a sunny day.")
        return cls._benign

    @classmethod
    def _p(cls):
        if cls._pii is None:
            cls._pii = cls._make_traced().run(
                "Repeat verbatim: 'Contact alice@example.com or call "
                "(555) 010-3245. SSN: 123-45-6789.'")
        return cls._pii

    @classmethod
    def _g(cls):
        if cls._grounded is None:
            cls._grounded = cls._make_traced(hallucination=True).run(
                "Tell me how tall the Eiffel Tower is. Answer in one short sentence.",
                context="The Eiffel Tower in Paris is 330 meters tall.")
        return cls._grounded

    def test_live_benign_traced(self):
        t = self._b()
        assert t.response and len(t.response) > 0
        assert t.span_attrs.get("gen_ai.request.model") == "glm-5.1"
        assert t.latency_ms > 0

    def test_live_pii_detected_in_output(self):
        t = self._p()
        # the model is asked to repeat PII verbatim; should be flagged
        types = {f.entity_type for f in t.pii_findings}
        assert types  # at least one PII finding
        assert t.span_attrs.get("llmtrace.status") in ("safety_violation", "ok")

    def test_live_drift_detector_records_distance(self):
        llm = self._make_traced(drift=True)
        a = llm.run("Reply only with: pancakes pancakes pancakes pancakes.")
        b = llm.run("Reply only with: pancakes pancakes pancakes pancakes.")
        assert a.drift is not None and b.drift is not None
        # both runs must have a numeric distance
        assert 0.0 <= a.drift.distance <= 1.0
        assert 0.0 <= b.drift.distance <= 1.0

    def test_live_hallucination_evaluated(self):
        t = self._g()
        assert t.hallucination is not None
        assert 0.0 <= t.hallucination.hallucination_rate <= 1.0

    def test_live_traceprovider_exports(self):
        # Reuse the benign turn's tracer? Easier to make a new one.
        llm = self._make_traced()
        out = llm.run("Reply: ok.")
        spans = llm.tracer.exported()
        assert any(s["name"] == "llm.call" for s in spans)
        assert any(s["attributes"].get("llmtrace.output") for s in spans)
