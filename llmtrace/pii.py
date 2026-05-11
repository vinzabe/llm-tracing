"""PII detector with presidio + regex fallback.

Why two paths? `presidio-analyzer` is excellent but requires spaCy models
that can fail to load in air-gapped environments. We keep a regex fallback
so the detector is always usable in some form.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class PIIFinding:
    entity_type: str
    start: int
    end: int
    score: float
    snippet: str
    source: str = "presidio"   # or "regex"

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "start": self.start,
            "end": self.end,
            "score": self.score,
            "snippet": self.snippet[:200],
            "source": self.source,
        }


# Regex fallback rules
_REGEX_RULES: list[tuple[str, re.Pattern[str], float]] = [
    ("EMAIL_ADDRESS", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), 0.95),
    ("US_SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0.95),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,19}\b"), 0.8),
    ("PHONE_NUMBER", re.compile(r"\b\+?\d{1,3}[ -]?\(?\d{2,4}\)?[ -]?\d{3,4}[ -]?\d{3,4}\b"), 0.75),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), 0.85),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), 0.99),
    ("GITHUB_TOKEN", re.compile(r"\bghp_[A-Za-z0-9]{36}\b"), 0.99),
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), 0.99),
    ("US_PASSPORT", re.compile(r"\b[A-Z][0-9]{8}\b"), 0.6),
    ("URL", re.compile(r"https?://[A-Za-z0-9._\-/:?&=%#]+"), 0.5),
]


class PIIDetector:
    def __init__(self,
                 use_presidio: bool = True,
                 minimum_score: float = 0.4,
                 entities: Iterable[str] | None = None) -> None:
        self.minimum_score = minimum_score
        self.entities = tuple(entities) if entities else None
        self._presidio_engine = None
        if use_presidio:
            try:
                from presidio_analyzer import AnalyzerEngine  # type: ignore
                self._presidio_engine = AnalyzerEngine()
            except Exception:
                self._presidio_engine = None

    @property
    def backend(self) -> str:
        return "presidio" if self._presidio_engine is not None else "regex"

    def detect(self, text: str) -> list[PIIFinding]:
        if not text:
            return []
        if self._presidio_engine is not None:
            try:
                return self._detect_presidio(text)
            except Exception:
                pass  # fall back
        return self._detect_regex(text)

    def _detect_presidio(self, text: str) -> list[PIIFinding]:
        kwargs = {"text": text, "language": "en", "score_threshold": self.minimum_score}
        if self.entities:
            kwargs["entities"] = list(self.entities)
        results = self._presidio_engine.analyze(**kwargs)
        out: list[PIIFinding] = []
        for r in results:
            out.append(PIIFinding(
                entity_type=r.entity_type,
                start=r.start,
                end=r.end,
                score=float(r.score),
                snippet=text[r.start:r.end],
                source="presidio",
            ))
        # Dedupe by (entity_type, start, end)
        seen: set[tuple[str, int, int]] = set()
        dedup: list[PIIFinding] = []
        for f in out:
            key = (f.entity_type, f.start, f.end)
            if key in seen:
                continue
            seen.add(key)
            dedup.append(f)
        return dedup

    def _detect_regex(self, text: str) -> list[PIIFinding]:
        out: list[PIIFinding] = []
        for ent, rx, score in _REGEX_RULES:
            if self.entities and ent not in self.entities:
                continue
            for m in rx.finditer(text):
                if score < self.minimum_score:
                    continue
                out.append(PIIFinding(
                    entity_type=ent,
                    start=m.start(),
                    end=m.end(),
                    score=score,
                    snippet=m.group(0),
                    source="regex",
                ))
        return out
