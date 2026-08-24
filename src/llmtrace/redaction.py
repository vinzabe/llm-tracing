"""Redaction applied at capture time — before a span is stored or exported.

Patterns cover the high-frequency leaks (email, phone, card, SSN, common API key
shapes). Redaction is length-preserving-ish and labelled, so a trace stays useful
for debugging ("the prompt had an email here") without retaining the value.
"""
from __future__ import annotations

import dataclasses
import re

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?\d{1,2}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)")),
    ("AWS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GITHUB_PAT", re.compile(r"\bghp_[A-Za-z0-9]{36}\b")),
    ("BEARER", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*")),
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


@dataclasses.dataclass(frozen=True, slots=True)
class RedactionResult:
    text: str
    counts: tuple[tuple[str, int], ...]   # what was removed, by label

    @property
    def redacted_any(self) -> bool:
        return bool(self.counts)


def redact(text: str) -> RedactionResult:
    """Scrub sensitive values, replacing each with a labelled placeholder."""
    counts: dict[str, int] = {}
    out = text
    for label, pattern in _PATTERNS:
        out, n = pattern.subn(f"[{label}_REDACTED]", out)
        if n:
            counts[label] = counts.get(label, 0) + n
    return RedactionResult(out, tuple(sorted(counts.items())))
