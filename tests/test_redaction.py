"""Redaction is the security-critical part: it must catch the common leaks."""
from llmtrace.redaction import redact


def test_email_redacted():
    r = redact("contact me at alice@example.com please")
    assert "alice@example.com" not in r.text
    assert "[EMAIL_REDACTED]" in r.text


def test_card_redacted():
    r = redact("card 4111 1111 1111 1111 exp 12/28")
    assert "4111" not in r.text


def test_ssn_redacted():
    assert "123-45-6789" not in redact("ssn 123-45-6789").text


def test_aws_key_redacted():
    r = redact("key AKIAIOSFODNN7EXAMPLE here")
    assert "AKIAIOSFODNN7EXAMPLE" not in r.text


def test_github_pat_redacted():
    tok = "ghp_" + "a" * 36
    assert tok not in redact(f"token {tok}").text


def test_bearer_redacted():
    r = redact("Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345")
    assert "abcdefghijklmnopqrstuvwxyz012345" not in r.text


def test_private_key_header_redacted():
    assert "BEGIN RSA PRIVATE KEY" not in redact(
        "-----BEGIN RSA PRIVATE KEY-----").text


def test_clean_text_untouched():
    r = redact("summarize this quarterly report in three bullets")
    assert not r.redacted_any
    assert r.text == "summarize this quarterly report in three bullets"


def test_counts_reported():
    r = redact("a@b.com and c@d.com")
    assert dict(r.counts)["EMAIL"] == 2


def test_multiple_types_counted():
    r = redact("mail a@b.com key AKIAIOSFODNN7EXAMPLE")
    labels = dict(r.counts)
    assert "EMAIL" in labels and "AWS_KEY" in labels
