"""The sweep's live set (``two_tier_rows.LiveKeys``) holds every vector key a full build made,
kept from the walk's start to the sweep at its end. As a set of ``(kind, object_id)`` tuples it
held 84 bytes a key for short ids (more for prod's longer ones) through the build's memory peak
(batch 5, the index memory probe); ``LiveKeys`` holds an 8-byte digest a key. It must answer
membership as the set did; a digest collision can only keep a dead vector, never delete a live
one."""

from __future__ import annotations

import tracemalloc
from typing import List, Tuple

import pytest

from podcast_scraper.search.two_tier_rows import LiveKeys

pytestmark = [pytest.mark.unit]

Key = Tuple[str, str]


def _keys(n: int) -> List[Key]:
    return [("transcript", f"ep-{i}#c{i % 7}") for i in range(n)] + [
        ("insight", f"ep-{i}#i") for i in range(n // 2)
    ]


def test_it_answers_membership_as_the_set_of_its_keys() -> None:
    keys = _keys(3000)
    live = LiveKeys()
    live.update(keys[:2000])
    assert all(k in live for k in keys[:2000])
    assert not any(k in live for k in keys[2000:])
    live.update(keys[2000:])
    live.add(("news", "n-1"))
    assert all(k in live for k in keys)
    assert ("news", "n-1") in live
    assert ("news", "n-2") not in live
    assert ("insight", "ep-1#c1") not in live, "the kind is part of the key"
    assert ["news", "n-1"] in live, "a pair as a database row returns it is a key"
    assert "news" not in live and ("news", "n-1", "x") not in live and (1, "n-1") not in live
    live.add(("news", "1"))
    assert ("news", 1) not in live, "a set holds no int id for a str one"


def test_its_length_counts_each_key_once() -> None:
    keys = _keys(500)
    live = LiveKeys()
    live.update(keys)
    live.update(keys[:100])
    live.add(keys[0])
    assert len(live) == len(set(keys))
    assert len(LiveKeys()) == 0


def test_the_kind_and_the_id_are_not_joined_ambiguously() -> None:
    live = LiveKeys()
    live.add(("ab", "c"))
    live.add(("x\0", "y"))
    assert ("a", "bc") not in live
    assert ("x", "\0y") not in live
    assert ("ab", "c") in live and ("x\0", "y") in live


def test_a_key_held_costs_about_eight_bytes() -> None:
    keys = _keys(100_000)
    assert ("warm", "up") not in LiveKeys()  # numpy's first sort loads modules: not a key's cost
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        live = LiveKeys()
        live.update(iter(keys))
        assert keys[-1] in live
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert len(live) == len(keys)
    assert held < 16 * len(keys), f"{held / len(keys):.1f} bytes a key"
