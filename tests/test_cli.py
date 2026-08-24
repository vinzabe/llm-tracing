import json

import pytest

from llmtrace.cli import EXIT_BUDGET, EXIT_OK, main


def _log(tmp_path, rows):
    p = tmp_path / "log.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)


def test_replay_reports_cost_and_redaction(tmp_path, capsys):
    rows = [{"trace_id": "1", "model": "small", "prompt": "mail a@b.com",
             "completion": "ok", "input_tokens": 100, "output_tokens": 50,
             "latency_ms": 120}]
    assert main(["replay", _log(tmp_path, rows)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "EMAIL" in out and "calls" in out


def test_replay_never_prints_raw_pii(tmp_path, capsys):
    rows = [{"trace_id": "1", "model": "small", "prompt": "mail secret@corp.com",
             "completion": "", "input_tokens": 1, "output_tokens": 1,
             "latency_ms": 1}]
    main(["replay", _log(tmp_path, rows), "--json"])
    assert "secret@corp.com" not in capsys.readouterr().out


def test_budget_guard_exits_2(tmp_path, capsys):
    rows = [{"model": "large", "input_tokens": 1_000_000,
             "output_tokens": 1_000_000, "latency_ms": 1}]
    assert main(["replay", _log(tmp_path, rows), "--budget", "0.001"]) == EXIT_BUDGET


def test_redact_subcommand(capsys):
    main(["redact", "reach me at x@y.com"])
    assert "x@y.com" not in capsys.readouterr().out


def test_version():
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
