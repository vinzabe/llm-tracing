"""CLI: replay a JSONL of prompts/responses through the safety pipeline."""
from __future__ import annotations

import argparse
import json
import sys

from .drift import DriftDetector
from .hallucination import HallucinationDetector
from .pii import PIIDetector
from .pipeline import TracedLLM
from .tracer import LLMTracer


def _cmd_replay(args: argparse.Namespace) -> int:
    tracer = LLMTracer(service_name="replay")
    pii = PIIDetector(use_presidio=not args.no_presidio)
    drift = DriftDetector(force_lexical=True) if args.drift else None
    halluc = HallucinationDetector() if args.hallucination else None

    with open(args.input) as fh:
        records = [json.loads(line) for line in fh if line.strip()]

    out_records = []
    for rec in records:
        prompt = rec.get("prompt", "")
        response = rec.get("response", "")
        context = rec.get("context")
        traced = TracedLLM(
            generate_fn=lambda _p, _r=response: _r,
            model=rec.get("model", "unknown"),
            tracer=tracer,
            pii_detector=pii,
            drift_detector=drift,
            hallucination_detector=halluc,
        ).run(prompt, context=context)
        out_records.append(traced.to_dict())

    payload = {"records": out_records, "exported_spans": tracer.exported()}
    if args.output == "-":
        print(json.dumps(payload, indent=2, default=str))
    else:
        with open(args.output, "w") as fh:
            json.dump(payload, fh, indent=2, default=str)
    tracer.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("llmtrace")
    sub = parser.add_subparsers(dest="cmd", required=True)
    replay = sub.add_parser("replay")
    replay.add_argument("input", help="JSONL of {prompt, response, context?} records")
    replay.add_argument("-o", "--output", default="-")
    replay.add_argument("--no-presidio", action="store_true")
    replay.add_argument("--drift", action="store_true")
    replay.add_argument("--hallucination", action="store_true")
    replay.set_defaults(fn=_cmd_replay)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
