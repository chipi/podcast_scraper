"""``TopicEmbeddingProvider.topic_vectors`` keeps one float32 array, not a Python list per topic.

Eval measured topic_similarity's cold run at 3,364 MiB against the 2,560 MiB pipeline limit
(2026-12-29): the batch encoder turned every float32 vector into a list of Python floats (24 bytes
an element, plus the list) and the provider cached those lists. The batch path now returns one
float32 matrix's rows, with the same values: sentence-transformers encodes in float32, so the old
lists held exactly those float32 values widened to float64.
"""

from __future__ import annotations

import asyncio
from typing import Any, List

import numpy as np
import pytest

from podcast_scraper.enrichment.provider_types.embedding import sentence_transformer_local as stl
from podcast_scraper.enrichment.scorers.embedding import TopicEmbeddingProvider

pytestmark = [pytest.mark.unit]

_TEXTS = ["climate policy", "interest rates", "", "machine learning", "the housing market"]


class _FakeModel:
    """sentence-transformers' encode: one float32 row per text, deterministic per text."""

    def encode(self, texts: Any, batch_size: int = 32) -> Any:
        if isinstance(texts, str):
            return self._row(texts)
        return np.stack([self._row(t) for t in texts]).astype(np.float32)

    def _row(self, text: str) -> Any:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return rng.standard_normal(384).astype(np.float32) / 7.0


def _encoder() -> Any:
    enc = stl._LazyEncoder("all-MiniLM-L6-v2", None)
    enc._model = _FakeModel()
    return enc


def _old_encode_batch(model: _FakeModel, texts: List[str]) -> List[List[float]]:
    # The shape before this change, kept here as the reference for identical values.
    return [[float(x) for x in vec] for vec in model.encode(texts, batch_size=64)]


def test_the_batch_encoder_returns_one_float32_array_with_the_old_values() -> None:
    enc = _encoder()
    texts = [t for t in _TEXTS if t]
    new = enc.encode_batch(texts)
    assert isinstance(new, np.ndarray) and new.dtype == np.float32 and new.shape == (4, 384)
    old = _old_encode_batch(enc._model, texts)
    assert np.array_equal(new.astype(np.float64), np.asarray(old, dtype=np.float64))


def test_topic_vectors_returns_rows_of_one_array_and_caches_no_lists() -> None:
    enc = _encoder()
    # An empty id has no label and no stem to fall back to: the one topic that maps to None.
    labels = {f"topic:{i}": t for i, t in enumerate(_TEXTS) if t}
    provider = TopicEmbeddingProvider(
        embed_text=enc, embed_texts=enc.encode_batch, labels=labels, model_marker="m"
    )
    named = list(labels)
    ids = named[:2] + [""] + named[2:]
    out = asyncio.run(provider.topic_vectors(ids))
    old = dict(zip(named, _old_encode_batch(enc._model, [labels[i] for i in named])))
    assert out[""] is None
    rows = [out[i] for i in named]
    assert all(isinstance(r, np.ndarray) and r.dtype == np.float32 for r in rows)
    assert all(r.base is not None for r in rows)
    assert len({id(r.base) for r in rows}) == 1
    for tid, vec in old.items():
        assert np.array_equal(np.asarray(out[tid], dtype=np.float64), np.asarray(vec))
    assert not any(isinstance(v, list) for v in provider._cache.values())
    again = asyncio.run(provider.topic_vectors(ids))
    assert all(again[i] is out[i] for i in ids)


def test_the_consumers_operations_work_on_the_rows() -> None:
    # What topic_similarity does with a batch (Common at 7773977b): .get, len, and a row copy.
    enc = _encoder()
    labels = {"t:a": "climate policy", "t:b": "interest rates"}
    provider = TopicEmbeddingProvider(embed_text=enc, embed_texts=enc.encode_batch, labels=labels)
    batch = asyncio.run(provider.topic_vectors(list(labels)))
    mat = np.empty((2, 384), dtype=np.float64)
    for i, tid in enumerate(sorted(labels)):
        vec = batch.get(tid)
        assert vec is not None and len(vec) == 384
        mat[i] = vec
    assert np.array_equal(mat[0], np.asarray(_old_encode_batch(enc._model, ["climate policy"])[0]))


def test_a_list_backend_keeps_its_exact_values_and_ragged_rows_still_work() -> None:
    exact = [[0.5, 0.25], [1.0, -2.0]]
    inexact = [[0.1, 0.2], [0.3, 0.4]]
    ragged = [[0.5, 0.25, 1.0], [0.75]]
    labels = {"t:a": "a", "t:b": "b"}

    def no_single(text: str) -> List[float]:
        return []

    for given, dtype in ((exact, np.float32), (inexact, np.float64), (ragged, np.float32)):

        def backend(texts: List[str], g: List[List[float]] = given) -> List[List[float]]:
            return g

        provider = TopicEmbeddingProvider(embed_text=no_single, embed_texts=backend, labels=labels)
        out = asyncio.run(provider.topic_vectors(["t:a", "t:b"]))
        for tid, want in zip(["t:a", "t:b"], given):
            assert out[tid].dtype == dtype
            assert out[tid].tolist() == want
        assert asyncio.run(provider.topic_vector("t:a")) == given[0]
