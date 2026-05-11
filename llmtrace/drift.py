"""Semantic-drift detector.

Compares each new utterance to a rolling baseline of recent utterances.
Two modes:

  * **embeddings** -- sentence-transformers (lazy-loaded). Compares cosine
    distance to the mean of the baseline.
  * **lexical** -- 4-gram Jaccard distance. Used when sentence-transformers
    is unavailable or `force_lexical=True`.

`DriftResult` returns:

  - `distance` (0..1) -- how far the new utterance is from the baseline
  - `drifted`         -- bool, ``distance >= threshold``
  - `mode`            -- which backend was used
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DriftResult:
    distance: float
    drifted: bool
    mode: str
    threshold: float
    baseline_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance": self.distance,
            "drifted": self.drifted,
            "mode": self.mode,
            "threshold": self.threshold,
            "baseline_size": self.baseline_size,
        }


def _ngrams(s: str, n: int = 4) -> set[str]:
    s = s.lower()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _jaccard_distance(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    if union == 0:
        return 0.0
    return 1.0 - inter / union


def _cosine_distance(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-9
    nb = math.sqrt(sum(x * x for x in b)) or 1e-9
    return max(0.0, 1.0 - dot / (na * nb))


class DriftDetector:
    def __init__(self,
                 *, threshold: float = 0.55,
                 window_size: int = 8,
                 force_lexical: bool = False,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.threshold = threshold
        self.window_size = window_size
        self.force_lexical = force_lexical
        self.model_name = model_name
        self._baseline_emb: collections.deque = collections.deque(maxlen=window_size)
        self._baseline_ngrams: collections.deque = collections.deque(maxlen=window_size)
        self._model = None
        self._tried_model = False

    @property
    def mode(self) -> str:
        if self.force_lexical:
            return "lexical"
        return "embeddings" if (self._model is not None or not self._tried_model) else "lexical"

    def _ensure_model(self):
        if self.force_lexical or self._tried_model:
            return
        self._tried_model = True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._model = SentenceTransformer(self.model_name)
        except Exception:
            self._model = None

    def _embed(self, text: str) -> list[float] | None:
        if self.force_lexical:
            return None
        self._ensure_model()
        if self._model is None:
            return None
        try:
            vec = self._model.encode([text])[0]
            return [float(x) for x in vec]
        except Exception:
            return None

    def update(self, text: str) -> DriftResult:
        """Compute drift for *text* against the current baseline, then add
        *text* to the baseline."""
        emb = self._embed(text)
        ngs = _ngrams(text)

        if emb is not None and self._baseline_emb:
            # average the baseline embeddings
            dims = len(emb)
            avg = [0.0] * dims
            for v in self._baseline_emb:
                for i in range(dims):
                    avg[i] += v[i]
            for i in range(dims):
                avg[i] /= len(self._baseline_emb)
            d = _cosine_distance(emb, avg)
            mode = "embeddings"
        elif self._baseline_ngrams:
            # mean Jaccard distance to each baseline entry
            ds = [_jaccard_distance(ngs, b) for b in self._baseline_ngrams]
            d = sum(ds) / len(ds)
            mode = "lexical"
        else:
            d = 0.0
            mode = "embeddings" if emb is not None else "lexical"

        # update baselines (after measurement)
        if emb is not None:
            self._baseline_emb.append(emb)
        self._baseline_ngrams.append(ngs)

        return DriftResult(
            distance=float(d),
            drifted=d >= self.threshold and (len(self._baseline_emb) > 0 or len(self._baseline_ngrams) > 1),
            mode=mode,
            threshold=self.threshold,
            baseline_size=max(len(self._baseline_emb), len(self._baseline_ngrams)),
        )

    def reset(self) -> None:
        self._baseline_emb.clear()
        self._baseline_ngrams.clear()
