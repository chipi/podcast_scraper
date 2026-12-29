"""The index build's ``metadata.json`` sidecar is streamed, never held whole (database's review R13:
on g66 the one-string write held 2.3 GB and raised the write's peak by 2,934 MiB)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.search import two_tier_indexer


class _Backend:
    def write_index_meta(self, _model_id: str) -> None:
        pass

    def create_indices(self, rebuild: frozenset = frozenset()) -> None:
        pass

    def compact(self, *, only_if_due: bool = False) -> None:
        pass


def test_the_sidecar_is_the_same_bytes_and_is_never_one_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_metadata = {
        "b:1": {"doc_type": "quote", "char_start": 3, "speaker": "Zoë \U0001f399"},
        "a:1": {"doc_type": "transcript", "char_start": 0, "char_end": 9},
    }
    dumps = json.dumps

    def no_whole_document(obj: Any, *args: Any, **kwargs: Any) -> str:
        assert obj is not index_metadata, "metadata.json built as one string"
        return dumps(obj, *args, **kwargs)

    monkeypatch.setattr(two_tier_indexer.json, "dumps", no_whole_document)
    lance_path = tmp_path / "search" / "lance_index"
    lance_path.mkdir(parents=True)
    two_tier_indexer._finalize_index_build(
        _Backend(),  # type: ignore[arg-type]
        lance_path,
        clear_requested=False,
        pre_existing_tiers=set(),
        overwritten_tiers=set(),
        index_metadata=index_metadata,
        model_id="m",
    )
    written = (lance_path.parent / "metadata.json").read_bytes()
    assert written == dumps(index_metadata, ensure_ascii=False, sort_keys=True).encode("utf-8")
