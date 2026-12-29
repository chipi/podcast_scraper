"""Concrete ``NliScorer`` implementations.

Two shipped:

* :class:`FixedNliScorer` — deterministic, dependency-free. Returns
  scripted ``NliScore`` for known ``(premise, hypothesis)`` pairs;
  defaults to a configurable neutral score for unknown pairs. Used by
  tests + CI smoke ([[feedback_no_llm_in_ci]]).

* :class:`DeBERTaNliScorer` — production-shape lazy wrapper around the
  ``cross-encoder/nli-deberta-v3-small`` model via
  ``sentence-transformers``. The model is loaded on first ``score``
  call (no import-time penalty). Loading failures raise
  :class:`podcast_scraper.enrichment.resilience.ModelLoadError` so the
  ML tier's RETRYABLE_ONCE policy applies; per-call exceptions raise
  :class:`podcast_scraper.enrichment.resilience.ScorerTimeoutError` so
  the executor retries per the ML-tier policy (2 retries, 60s max
  backoff, circuit at 3).

Operators integrate the real scorer via the optional ``[ml]`` extra;
omitting it leaves the production scorer permanently in a non-usable
state, which is fine for airgapped_thin and other no-ML profiles.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Any

from podcast_scraper.enrichment.scorers.protocol import NliScore

#: Pairs per forward pass in ``score_batch``, which the nightly chain's derive link needs to fit
#: 2,560 MiB. At 16 the extension's canonical build peaked at 1,392 MiB instead of 2,077 (64) with a
#: byte-identical payload (batch 5 row 50, ing39). 8, not 16: on the 1,024 longest texts of pub0096
#: ``predict`` peaked at 2,697 MiB at 16 and 2,074 at 8, and 8 was faster; 8 and 16 scored exactly
#: what 64 did on those plus 1,024 random texts, with no label or gate flip (Eval, 2026-12-29).
NLI_PREDICT_BATCH_SIZE = 8


@dataclass
class FixedNliScorer:
    """Deterministic ``NliScorer`` for tests + CI smoke.

    Pre-populate ``scores`` keyed by ``(premise, hypothesis)`` tuples;
    pairs that aren't in the map return ``default``.
    """

    scores: dict[tuple[str, str], NliScore] = field(default_factory=dict)
    default: NliScore = field(default_factory=lambda: NliScore(0.05, 0.85, 0.10))

    async def score(self, premise: str, hypothesis: str) -> NliScore:
        """NliScorer.score impl — returns scripted score per (premise, hypothesis)."""
        await asyncio.sleep(0)
        return self.scores.get((premise, hypothesis), self.default)

    async def score_batch(self, pairs: list[tuple[str, str]]) -> list[NliScore]:
        """Batch variant (#1817) — scripted lookup per pair, one list in/out."""
        return [await self.score(p, h) for p, h in pairs]


@dataclass
class DeBERTaNliScorer:
    """Lazy wrapper around ``cross-encoder/nli-deberta-v3-small``.

    Loads on first ``score`` call via ``sentence-transformers``'
    ``CrossEncoder``. Cost is recorded as ``0.0`` (CPU-only).

    Failures during model load raise ``ModelLoadError`` (RETRYABLE_ONCE
    per the ML-tier policy). Failures during a single ``predict()``
    call raise ``ScorerTimeoutError`` (RETRYABLE).
    """

    model_id: str = "cross-encoder/nli-deberta-v3-small"
    model_version: str = "v1"
    _model: object | None = field(default=None, init=False, repr=False)

    def _load(self) -> object:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover — ML extra not installed in CI
            from podcast_scraper.enrichment.resilience import ModelLoadError

            raise ModelLoadError(
                "sentence-transformers not installed; install the [ml] extra"
            ) from exc
        try:
            from podcast_scraper.config_constants import get_pinned_revision_for_model

            return CrossEncoder(
                self.model_id, revision=get_pinned_revision_for_model(self.model_id)
            )
        except Exception as exc:  # pragma: no cover — model unreachable
            from podcast_scraper.enrichment.resilience import ModelLoadError

            raise ModelLoadError(f"failed to load NLI model {self.model_id!r}: {exc}") from exc

    async def score(self, premise: str, hypothesis: str) -> NliScore:
        """NliScorer.score impl — lazy-load DeBERTa then predict the pair."""
        if self._model is None:
            self._model = await asyncio.to_thread(self._load)
        try:
            scores = await asyncio.to_thread(
                self._model.predict, [(premise, hypothesis)]  # type: ignore[attr-defined]
            )
        except Exception as exc:  # pragma: no cover — runtime path
            from podcast_scraper.enrichment.resilience import ScorerTimeoutError

            raise ScorerTimeoutError(f"NLI predict failed: {exc}") from exc
        # CrossEncoder for nli-deberta-v3-small returns raw LOGITS in
        # [contradiction, entailment, neutral] order per HF model card. Softmax
        # them into calibrated probabilities so ``.contradiction`` is in [0, 1]
        # and the enricher threshold is a probability, not a raw-logit cutoff.
        # The pre-fix passthrough thresholded logits at 0.5 and flagged ~23% of
        # all cross-Person pairs (0% precision on prod-v2); see #1106
        # (which reimagined that detector as the entailment-side ``topic_consensus``).
        try:
            row = scores[0]
        except Exception:  # pragma: no cover
            row = scores
        try:
            c_logit, e_logit, n_logit = float(row[0]), float(row[1]), float(row[2])
        except Exception:  # pragma: no cover — unexpected shape
            return NliScore(contradiction=0.0, neutral=1.0, entailment=0.0, cost_usd=0.0)
        peak = max(c_logit, e_logit, n_logit)
        exp_c, exp_e, exp_n = (
            math.exp(c_logit - peak),
            math.exp(e_logit - peak),
            math.exp(n_logit - peak),
        )
        total = exp_c + exp_e + exp_n
        return NliScore(
            contradiction=exp_c / total,
            entailment=exp_e / total,
            neutral=exp_n / total,
            cost_usd=0.0,
        )

    @staticmethod
    def _softmax_row(row: Any) -> NliScore:
        """Logits ``[contradiction, entailment, neutral]`` → calibrated NliScore."""
        try:
            c_logit, e_logit, n_logit = float(row[0]), float(row[1]), float(row[2])
        except Exception:  # pragma: no cover — unexpected shape
            return NliScore(contradiction=0.0, neutral=1.0, entailment=0.0, cost_usd=0.0)
        peak = max(c_logit, e_logit, n_logit)
        exp_c = math.exp(c_logit - peak)
        exp_e = math.exp(e_logit - peak)
        exp_n = math.exp(n_logit - peak)
        total = exp_c + exp_e + exp_n
        return NliScore(
            contradiction=exp_c / total,
            entailment=exp_e / total,
            neutral=exp_n / total,
            cost_usd=0.0,
        )

    async def score_batch(self, pairs: list[tuple[str, str]]) -> list[NliScore]:
        """#1817: ONE ``CrossEncoder.predict`` call for many pairs.

        The per-pair ``score()`` path costs one model invocation per pair — the
        mechanism behind the 2026-08-24 hours-long prod baseline. Batching is
        10-50x on the same CPU. Same softmax calibration per row as ``score``.
        """
        if not pairs:
            return []
        if self._model is None:
            self._model = await asyncio.to_thread(self._load)
        try:
            rows = await asyncio.to_thread(
                self._model.predict,  # type: ignore[attr-defined]
                list(pairs),
                batch_size=NLI_PREDICT_BATCH_SIZE,
            )
        except Exception as exc:  # pragma: no cover — runtime path
            from podcast_scraper.enrichment.resilience import ScorerTimeoutError

            raise ScorerTimeoutError(f"NLI batch predict failed: {exc}") from exc
        return [self._softmax_row(row) for row in rows]


__all__ = [
    "DeBERTaNliScorer",
    "FixedNliScorer",
]
