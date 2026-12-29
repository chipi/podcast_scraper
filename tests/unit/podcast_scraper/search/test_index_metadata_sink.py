"""Batch 5 row 48 (1): the rows build writes the metadata.json sidecar as it walks, instead of
holding every document's metadata until the end.

``index_metadata`` held every walked item's row metadata, skipped items too (250-350 MiB of Python
on ing39), for two readers at the end: the sidecar dump and the interest index, which keeps only
the KG rows' ``source_id`` and ``source_metadata_relative_path``. On a night that changed nothing
the finalize returns before the dump, so the whole map was held for the interest index alone. The
sink writes each entry to a temp file and keeps only the KG fields; the finalize renames the file
into place when the index changed and drops it when it did not.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from podcast_scraper.search.interest_index import build_interest_index
from podcast_scraper.search.two_tier_indexer import IndexMetadataSink

pytestmark = [pytest.mark.unit]

ENTRIES: Dict[str, Dict[str, Any]] = {
    "seg:1": {"doc_type": "transcript", "char_start": 0, "char_end": 9, "episode_id": "e1"},
    "kg_topic:t1": {
        "doc_type": "kg_topic",
        "source_id": "topic:ai",
        "source_metadata_relative_path": "feeds/a/run_1/metadata/0001 - x.metadata.json",
        "label": "AI, “quoted”",
    },
    "kg_entity:p1": {
        "doc_type": "kg_entity",
        "source_id": "person:ada",
        "source_metadata_relative_path": "feeds/a/run_1/metadata/0001 - x.metadata.json",
    },
}


def _pairs(path: Path) -> List[Tuple[str, Any]]:
    pairs: List[Tuple[str, Any]] = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=list
    )
    return pairs


def _fill(sink: IndexMetadataSink) -> None:
    for doc_id, meta in ENTRIES.items():
        sink[doc_id] = meta


def test_committed_sidecar_is_the_map_the_dict_dump_wrote(tmp_path: Path) -> None:
    sink = IndexMetadataSink(tmp_path / "metadata.json")
    _fill(sink)
    _commit(sink)
    assert json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8")) == ENTRIES
    assert [k for k, _ in _pairs(tmp_path / "metadata.json")] == list(ENTRIES)
    assert not list(tmp_path.glob(".metadata.json*"))


def test_it_keeps_only_what_the_interest_index_reads(tmp_path: Path) -> None:
    sink = IndexMetadataSink(tmp_path / "metadata.json")
    _fill(sink)
    assert set(sink.kg_entries) == {"kg_topic:t1", "kg_entity:p1"}
    assert all(
        set(v) <= {"doc_type", "source_id", "source_metadata_relative_path"}
        for v in sink.kg_entries.values()
    )
    assert build_interest_index(sink.kg_entries) == build_interest_index(ENTRIES)
    assert len(sink) == 3


def test_a_discarded_sink_leaves_the_old_sidecar_as_it_was(tmp_path: Path) -> None:
    (tmp_path / "metadata.json").write_text('{"old": {}}', encoding="utf-8")
    sink = IndexMetadataSink(tmp_path / "metadata.json")
    _fill(sink)
    sink.discard()
    assert (tmp_path / "metadata.json").read_text(encoding="utf-8") == '{"old": {}}'
    assert not list(tmp_path.glob(".metadata.json*"))


def test_an_empty_sink_commits_an_empty_object(tmp_path: Path) -> None:
    sink = IndexMetadataSink(tmp_path / "metadata.json")
    _commit(sink)
    assert json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8")) == {}


def test_a_doc_id_given_twice_reads_back_as_its_last_value_as_the_dict_kept(
    tmp_path: Path,
) -> None:
    sink = IndexMetadataSink(tmp_path / "metadata.json")
    sink["seg:1"] = {"doc_type": "transcript", "char_end": 1}
    sink["seg:1"] = {"doc_type": "transcript", "char_end": 2}
    _commit(sink)
    loaded = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert loaded == {"seg:1": {"doc_type": "transcript", "char_end": 2}}


def _commit(sink: IndexMetadataSink) -> None:
    """What _finalize_index_build does with a finished sink."""
    os.replace(sink.finish(), sink.sidecar_path)


def test_the_temp_file_is_one_the_os_names_beside_the_sidecar(tmp_path: Path) -> None:
    sink = IndexMetadataSink(tmp_path / "metadata.json")
    sink["seg:1"] = {"doc_type": "transcript"}
    temps = list(tmp_path.glob(".metadata.json.*.tmp"))
    assert len(temps) == 1 and not (tmp_path / "metadata.json").exists()
    assert sink.finish() == temps[0]


def test_a_dead_builds_temp_file_is_removed_by_the_next_sink(tmp_path: Path) -> None:
    (tmp_path / ".metadata.json.abc123.tmp").write_text('{"half', encoding="utf-8")
    IndexMetadataSink(tmp_path / "metadata.json")
    assert not list(tmp_path.glob(".metadata.json.*.tmp"))
