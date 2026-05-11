"""Hallucination detector.

Given an answer + supporting context (e.g. retrieved passages), score how
much of the answer's content is *grounded* in the context.

Strategy:

  1. Extract atomic factual claims from the answer (heuristic: sentences,
     trimmed; numeric facts surfaced as their own claims).
  2. For each claim, compute the maximum lexical (4-gram Jaccard) similarity
     to any context sentence. Optionally use sentence-transformers to compute
     cosine similarity if available.
  3. A claim is "supported" if its score >= ``support_threshold``.
  4. Overall hallucination_rate = 1 - supported / total.

We deliberately avoid an LLM-as-judge step here -- this module is the
*detector*, not the verdict. The LLM analyst in `analyst.py` can wrap it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|\S[^.!?]*$")
_NUM_FACT_RE = re.compile(r"\b\d{1,3}(?:[,.]\d{3})*(?:\.\d+)?(?:%|\s*(?:USD|EUR|GBP|kg|km|miles|years|hours))?\b")


@dataclass
class HallucinationResult:
    total_claims: int
    supported_claims: int
    hallucinated_claims: int
    hallucination_rate: float
    per_claim: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "lexical"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_claims": self.total_claims,
            "supported_claims": self.supported_claims,
            "hallucinated_claims": self.hallucinated_claims,
            "hallucination_rate": self.hallucination_rate,
            "per_claim": self.per_claim,
            "mode": self.mode,
        }


def _split_sentences(text: str) -> list[str]:
    out = [s.strip() for s in _SENTENCE_RE.findall(text)]
    return [s for s in out if s and len(s) >= 3]


def _ngrams(s: str, n: int = 4) -> set[str]:
    s = re.sub(r"\s+", " ", s.lower()).strip()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


class HallucinationDetector:
    def __init__(self,
                 *, support_threshold: float = 0.25,
                 use_embeddings: bool = False,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.support_threshold = support_threshold
        self.use_embeddings = use_embeddings
        self.model_name = model_name
        self._model = None
        self._tried_model = False

    def _ensure_model(self):
        if self._tried_model:
            return
        self._tried_model = True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._model = SentenceTransformer(self.model_name)
        except Exception:
            self._model = None

    @property
    def mode(self) -> str:
        if self.use_embeddings and self._model is None and not self._tried_model:
            return "embeddings"
        if self.use_embeddings and self._model is not None:
            return "embeddings"
        return "lexical"

    def evaluate(self, answer: str, context: str | list[str]) -> HallucinationResult:
        if isinstance(context, list):
            ctx_sents = []
            for chunk in context:
                ctx_sents.extend(_split_sentences(chunk))
        else:
            ctx_sents = _split_sentences(context)
        ctx_grams = [_ngrams(s) for s in ctx_sents] if ctx_sents else []

        claims: list[str] = _split_sentences(answer)
        # add bare numeric facts as their own atomic claim
        for nm in _NUM_FACT_RE.findall(answer):
            if nm not in claims:
                claims.append(nm)
        # dedupe (preserve order)
        seen: set[str] = set()
        deduped: list[str] = []
        for c in claims:
            if c in seen:
                continue
            seen.add(c)
            deduped.append(c)
        claims = deduped

        if self.use_embeddings:
            self._ensure_model()

        # Concatenated context for substring search (numeric / proper-noun facts)
        ctx_joined = " ".join(ctx_sents) if ctx_sents else ""
        ctx_lower = ctx_joined.lower()

        per_claim: list[dict[str, Any]] = []
        supported = 0
        for c in claims:
            grams = _ngrams(c)
            best = 0.0
            for cg in ctx_grams:
                best = max(best, _jaccard(grams, cg))
            # exact-substring boost: short claims (numbers, named entities)
            # should count as supported if they appear verbatim in context.
            if len(c) <= 32 and c.lower() in ctx_lower:
                best = max(best, 1.0)
            if self.use_embeddings and self._model is not None and ctx_sents:
                try:
                    cv = self._model.encode([c])[0]
                    ctxv = self._model.encode(ctx_sents)
                    import math
                    def cos(a, b):
                        dot = sum(x * y for x, y in zip(a, b))
                        na = math.sqrt(sum(x * x for x in a)) or 1e-9
                        nb = math.sqrt(sum(x * x for x in b)) or 1e-9
                        return dot / (na * nb)
                    best = max(best, max(cos(cv, v) for v in ctxv))
                except Exception:
                    pass
            ok = best >= self.support_threshold
            supported += int(ok)
            per_claim.append({
                "claim": c[:240],
                "best_score": float(best),
                "supported": ok,
            })

        total = len(claims)
        hallucinated = total - supported
        rate = (hallucinated / total) if total > 0 else 0.0
        return HallucinationResult(
            total_claims=total,
            supported_claims=supported,
            hallucinated_claims=hallucinated,
            hallucination_rate=rate,
            per_claim=per_claim,
            mode=self.mode,
        )
