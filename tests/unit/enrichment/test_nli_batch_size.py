"""Batch 5 row 50: the NLI scorer predicts 8 pairs a batch, not 64.

The derive link of the nightly chain has to fit 2,560 MiB. Ingestion measured the extension's
canonical build on ing39: at 16 pairs a batch its peak fell from 2,077 to 1,392 MiB and its time
from 502 s to 455 s, with a byte-identical payload (same sha256). 8 followed (2026-12-29): Eval
measured ``predict`` on 1,024 of the longest texts at 6,485 MiB for 64, 2,697 for 16 and 2,074 for
8, and 8 faster; on those texts plus 1,024 random ones, 8 and 16 scored exactly what 64 did, with
no label or gate flip. The scores at 8 and 16 against 64 on a fixture are compared by
``tests/e2e/enrichment/test_nli_batch_16_matches_64.py`` (opt-in, real model). This pins the size
with a stub, so it needs no ``[ml]`` extra.
"""

from __future__ import annotations

import asyncio
from typing import Any, List

from podcast_scraper.enrichment.scorers import nli


class _RecordingModel:
    def __init__(self) -> None:
        self.calls: List[dict] = []

    def predict(self, pairs: List[Any], **kwargs: Any) -> List[List[float]]:
        self.calls.append({"n": len(pairs), **kwargs})
        return [[0.0, 0.0, 0.0] for _ in pairs]


def test_a_batch_is_predicted_8_pairs_at_a_time_in_one_call() -> None:
    scorer = nli.DeBERTaNliScorer()
    model = _RecordingModel()
    scorer._model = model
    pairs = [(f"premise {i}", f"hypothesis {i}") for i in range(40)]
    scores = asyncio.run(scorer.score_batch(pairs))
    assert len(scores) == 40
    assert model.calls == [{"n": 40, "batch_size": 8}]
    assert nli.NLI_PREDICT_BATCH_SIZE == 8
