"""The KG index keeps an entity's ref under a spelling only where it differs from the entity's own
ref (memory, batch 5 row 6), and :meth:`KgEntityIndex.resolve` answers as before.

On rhx_clone_rebuild4 (2026-12-28) the index held 194,465 refs, 97,697 of them under a spelling,
and 97,592 of those equal to the entity's ref by id, which ``resolve`` falls back to. The spelling
keys and slots were 12.8 of the index's own 258.1 MiB, in each of the api's two indexes (one per
viewer class).
"""

from __future__ import annotations

from collections import Counter

import pytest

from podcast_scraper.server import kg_index
from podcast_scraper.server.schemas import AppEntity, AppEntityRef

pytestmark = pytest.mark.unit


def _person(pid: str, name: str) -> AppEntity:
    return AppEntity(id=pid, name=name, kind="person")


def _spelled() -> tuple[dict, dict]:
    spellings: dict = {}
    refs: dict[str, AppEntityRef] = {}
    # One person, shown as "Ada" by the first item and "Ada King" by the second.
    kg_index._spell(spellings, refs, "podcast_episode", [_person("p:1", "Ada")], [], [], [], {})
    kg_index._spell(spellings, refs, "news_item", [_person("p:1", "Ada King")], [], [], [], {})
    kg_index._spell(spellings, refs, "news_item", [_person("p:1", "Ada")], [], [], [], {})
    return spellings, refs


def test_a_spellings_ref_is_kept_only_where_it_differs_from_the_entitys_own() -> None:
    _spellings, refs = _spelled()
    assert refs["person|p:1"].label == "Ada"
    assert "person|ada|p:1" not in refs
    assert refs["person|ada king|p:1"].label == "Ada King"


def test_resolve_answers_with_each_spellings_first_label_as_before() -> None:
    spellings, refs = _spelled()
    index = kg_index.KgEntityIndex(
        episodes=[],
        person_to_eps={},
        topic_to_eps={},
        org_to_eps={},
        person_ref_by_norm={},
        topic_ref_by_norm={},
        org_ref_by_norm={},
        spellings={k: {n: dict(c) for n, c in v.items()} for k, v in spellings.items()},
        refs=refs,
    )
    both = {"podcast_episode", "news_item"}
    assert index.resolve("person", "ada", both) == AppEntityRef(
        id="p:1", kind="person", label="Ada"
    )
    assert index.resolve("person", "ada king", both) == AppEntityRef(
        id="p:1", kind="person", label="Ada King"
    )
    assert index.resolve("person", "ada", {"podcast_episode"}) == AppEntityRef(
        id="p:1", kind="person", label="Ada"
    )
    assert index.resolve("person", "ada king", {"podcast_episode"}) is None
    assert spellings["person"]["ada"]["p:1"] == Counter({"podcast_episode": 1, "news_item": 1})
