"""Batch 5 row 50: 8 and 16 pairs a batch score what 64 did, on the real model (opt-in).

A batch pads every pair to the longest in it, so a smaller batch changes the padding each pair
sees, and with it the float sums in the attention. The softmax probabilities may then differ in
the last digits, never in what a threshold decides. ``TOLERANCE`` bounds the per-probability
difference. Ingestion's canonical build at 16 gave a byte-identical payload, so this bound is
looser than what production showed, and Eval's 2,048-text check at 8 and 16 differed by 0.0.

Marked ``ml_models`` like ``test_deberta_real_model_optin.py``; NOT run in CI:

    .venv/bin/pytest -o addopts="" -m ml_models tests/e2e/enrichment/test_nli_batch_16_matches_64.py
"""

from __future__ import annotations

import asyncio
from typing import Any, List, Tuple

import pytest

pytestmark = [pytest.mark.ml_models, pytest.mark.integration]

#: Largest allowed difference of one probability between the two batch sizes.
TOLERANCE = 1e-4

_PREMISES = [
    "Rates went up again this quarter.",
    "The central bank raised interest rates by half a point, its fourth rise this year, and said "
    "more would follow if inflation stayed above target through the winter months.",
    "She said the company had never been profitable.",
    "Our guest argued that remote work makes teams more productive, citing three studies and "
    "her own experience running a fully distributed engineering group for six years.",
    "The vaccine trial enrolled forty thousand people.",
    "Nobody on the panel thought the merger would be approved.",
]
_HYPOTHESES = [
    "Interest rates rose.",
    "Interest rates fell.",
    "The company made money.",
    "Remote work lowers productivity.",
    "The trial was small.",
    "The panel expected approval.",
    "Inflation is above target.",
]


def _pairs() -> List[Tuple[str, str]]:
    forward = [(p, h) for p in _PREMISES for h in _HYPOTHESES]
    return forward + [(h, p) for p, h in forward]


def _require_cached_model() -> None:
    pytest.importorskip("sentence_transformers", reason="install the [ml] extra")
    from huggingface_hub import try_to_load_from_cache

    from podcast_scraper.config_constants import get_pinned_revision_for_model
    from podcast_scraper.enrichment.scorers.nli import DeBERTaNliScorer

    model_id = DeBERTaNliScorer.model_id
    revision = get_pinned_revision_for_model(model_id)
    if not isinstance(try_to_load_from_cache(model_id, "config.json", revision=revision), str):
        pytest.skip(f"{model_id}@{revision} is not in HF_HUB_CACHE")


def _scores(scorer: Any, pairs: List[Tuple[str, str]]) -> List[Tuple[float, float, float]]:
    out = asyncio.run(scorer.score_batch(pairs))
    return [(s.contradiction, s.entailment, s.neutral) for s in out]


@pytest.mark.parametrize("batch_size", [8, 16])
def test_a_smaller_batch_scores_what_64_did(
    monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    _require_cached_model()
    from podcast_scraper.enrichment.scorers import nli

    pairs = _pairs()
    assert len(pairs) > 64, "the fixture must span more than one 64-pair batch"
    scorer = nli.DeBERTaNliScorer()
    monkeypatch.setattr(nli, "NLI_PREDICT_BATCH_SIZE", batch_size)
    smaller = _scores(scorer, pairs)
    monkeypatch.setattr(nli, "NLI_PREDICT_BATCH_SIZE", 64)
    at_64 = _scores(scorer, pairs)
    worst = max(abs(a - b) for x, y in zip(smaller, at_64) for a, b in zip(x, y))
    print(f"max |p{batch_size} - p64| over {len(pairs)} pairs x 3 = {worst:.3e}")
    assert worst <= TOLERANCE
