"""CLI: replay a JSONL call log through the tracer and report cost/latency/
redaction. Exit 0, or 2 if the budget would be exceeded, 1 on error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .tracer import BudgetExceeded, Tracer

EXIT_OK, EXIT_ERROR, EXIT_BUDGET = 0, 1, 2


def cmd_replay(a: argparse.Namespace) -> int:
    tracer = Tracer(budget_usd=a.budget)
    stopped = False
    for line in Path(a.log).read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        try:
            tracer.record(
                trace_id=d.get("trace_id", ""), model=d.get("model", "small"),
                prompt=d.get("prompt", ""), completion=d.get("completion", ""),
                input_tokens=int(d.get("input_tokens", 0)),
                output_tokens=int(d.get("output_tokens", 0)),
                latency_ms=float(d.get("latency_ms", 0.0)),
                error=d.get("error", ""))
        except BudgetExceeded as e:
            print(f"budget guard: {e}", file=sys.stderr)
            stopped = True
            break

    if a.json:
        print(json.dumps({
            "calls": len(tracer.spans), "total_cost_usd": tracer.total_cost(),
            "total_tokens": tracer.total_tokens(),
            "p50_latency_ms": tracer.latency_percentile(50),
            "p95_latency_ms": tracer.latency_percentile(95),
            "by_model": tracer.by_model(),
            "redactions": tracer.redaction_summary(),
            "budget_stopped": stopped}, indent=2))
    else:
        print(f"{len(tracer.spans)} calls  ${tracer.total_cost():.6f}  "
              f"{tracer.total_tokens()} tokens")
        print(f"  latency p50={tracer.latency_percentile(50):.0f}ms "
              f"p95={tracer.latency_percentile(95):.0f}ms")
        red = tracer.redaction_summary()
        print(f"  redacted at capture: {red or 'nothing sensitive found'}")
        for model, d in sorted(tracer.by_model().items()):
            print(f"  {model:<8} calls={int(d['calls'])} "
                  f"tokens={int(d['tokens'])} cost=${d['cost_usd']:.6f} "
                  f"errors={int(d['errors'])}")
        if stopped:
            print("  ⚠ stopped early: budget guard tripped")
    return EXIT_BUDGET if stopped else EXIT_OK


def cmd_redact(a: argparse.Namespace) -> int:
    from .redaction import redact
    r = redact(a.text if a.text is not None else sys.stdin.read())
    print(r.text)
    if r.redacted_any:
        print(f"  (redacted: {dict(r.counts)})", file=sys.stderr)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmtrace", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("replay", help="replay a JSONL call log")
    r.add_argument("log")
    r.add_argument("--budget", type=float, help="stop if spend would exceed this")
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=cmd_replay)

    d = sub.add_parser("redact", help="redact text the way capture would")
    d.add_argument("text", nargs="?")
    d.set_defaults(func=cmd_redact)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rc: int = args.func(args)
        return rc
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
