"""Batch 5 row 48 (4c): the index build can give the embedding model back once its walk is done.

The model is cached per process (``EmbeddingEvidenceBackend.get_or_load``) and was never
released, so the index held it, about 490 MiB on ing39, through compact and the index creation.
``release_embedding_models`` drops the cache and hands the freed memory back; a later embed loads
the model again.
"""

from __future__ import annotations

from typing import Any, List

import pytest

from podcast_scraper.providers.ml import embedding_loader
from podcast_scraper.providers.ml.embedding_loader import EmbeddingEvidenceBackend

pytestmark = [pytest.mark.unit]


@pytest.fixture
def trims(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    calls: List[str] = []
    monkeypatch.setattr(
        embedding_loader.memory, "release_freed_memory", lambda: calls.append("trim")
    )
    monkeypatch.setattr(EmbeddingEvidenceBackend, "_instances", {})
    return calls


def test_a_cached_model_is_dropped_and_its_memory_given_back(trims: List[str]) -> None:
    model: Any = object()
    EmbeddingEvidenceBackend._instances[("embedding", "m", "cpu")] = model
    assert embedding_loader.release_embedding_models() is True
    assert EmbeddingEvidenceBackend._instances == {}
    assert trims == ["trim"]


def test_with_no_model_loaded_nothing_happens(trims: List[str]) -> None:
    assert embedding_loader.release_embedding_models() is False
    assert trims == []
