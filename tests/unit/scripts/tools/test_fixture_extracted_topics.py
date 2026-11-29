"""The fixture corpora's split of authored and extracted topics (``extracted_topics.json``).

``scripts/tools/rewrite_fixture_kg_v3.py`` moved the builder's ``topic_source`` marker out of the KG
(KG 3.0 has no such property) into this file, and ``build_app_validation_corpus.py`` writes it with
``write_extracted_topics``. A builder entry the rewrite did not write (an empty list) would show as
a diff on the first regeneration (database's review of #2694).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = [pytest.mark.unit]

_REPO = Path(__file__).resolve().parents[4]
_CORPORA = [
    _REPO / "tests" / "fixtures" / "app-validation-corpus" / "v3",
    _REPO / "tests" / "fixtures" / "app-validation-corpus" / "public",
]


def _tool() -> ModuleType:
    path = _REPO / "scripts" / "tools" / "rewrite_fixture_kg_v3.py"
    spec = importlib.util.spec_from_file_location("rewrite_fixture_kg_v3", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("corpus", _CORPORA, ids=lambda p: p.name)
def test_every_listed_topic_is_a_topic_of_its_kg_file(corpus: Path) -> None:
    split = json.loads((corpus / "ground_truth" / "extracted_topics.json").read_text("utf-8"))
    assert split, corpus
    for key, ids in split.items():
        assert ids and ids == sorted(set(ids)), key
        kg = json.loads((corpus / f"{key}.kg.json").read_text(encoding="utf-8"))
        topics = {n["id"] for n in kg["nodes"] if n.get("type") == "Topic"}
        assert set(ids) <= topics, (key, sorted(set(ids) - topics))
        assert not any("topic_source" in (n.get("properties") or {}) for n in kg["nodes"]), key


def test_a_kg_file_with_no_extracted_topic_has_no_entry(tmp_path: Path) -> None:
    _tool().write_extracted_topics(tmp_path, {"b/two": ["topic:y", "topic:z"], "a/one": []})
    written = (tmp_path / "ground_truth" / "extracted_topics.json").read_text(encoding="utf-8")
    assert json.loads(written) == {"b/two": ["topic:y", "topic:z"]}
