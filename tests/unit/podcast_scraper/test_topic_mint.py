"""One topic id per label: GI and KG mint it through one helper, pinned by golden ids (CADR-003).

The golden file holds the exact id of every label in the 237 pairs reviewed for CADR-003 plus the
edge cases its decision 9 names. A change to any id is a corpus re-id, run through the record
framework; regenerating the golden file to make this test pass is not that.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper import graph_id_utils
from podcast_scraper.graph_id_utils import (
    canonical_topic_slug,
    load_topic_mint_exceptions,
    slugify_label,
    TOPIC_MINT_EXCEPTIONS,
    TOPIC_MINT_VERSION,
    topic_node_id,
)

pytestmark = pytest.mark.unit

_GOLDEN = json.loads(
    (
        Path(__file__).resolve().parents[2] / "fixtures" / "goldens" / "topic_mint_cadr003.json"
    ).read_text(encoding="utf-8")
)

_EXCEPTIONS12 = (
    "ai for development",
    "ai in intelligence",
    "ai ethics in governance",
    "strategy alignment",
    "integration infrastructure",
    "risk infrastructure",
    "leadership for resilience",
    "legacy of control",
    "technology and integration",
    "infrastructure adaptation",
    "machine learning",
    "resilience in storytelling",
)


def test_the_golden_file_was_written_by_this_mint_version() -> None:
    assert _GOLDEN["topic_mint_version"] == TOPIC_MINT_VERSION


@pytest.mark.parametrize("label,expected", sorted(_GOLDEN["ids"].items()))
def test_every_golden_label_mints_its_pinned_id(label: str, expected: str) -> None:
    assert topic_node_id(label) == expected


def test_the_golden_set_covers_the_reviewed_pairs_the_exceptions_and_the_edge_cases() -> None:
    labels = set(_GOLDEN["ids"])
    assert {lab for pair in _GOLDEN["pairs"] for lab in pair["labels"]} <= labels
    assert len(_GOLDEN["pairs"]) == 237
    assert set(_EXCEPTIONS12) <= labels
    assert any(len(slugify_label(lab, max_len=0)) > 80 for lab in labels)
    for edge in ("the a of", "", "   ", "Machine-Learning", "investor's outlook", "café culture"):
        assert edge in labels


def test_the_exceptions_are_the_twelve_reviewed_entries_keyed_by_plain_slug() -> None:
    assert TOPIC_MINT_EXCEPTIONS == frozenset(slugify_label(lab) for lab in _EXCEPTIONS12)


@pytest.mark.parametrize("label", _EXCEPTIONS12)
def test_an_exception_mints_its_plain_slug(label: str) -> None:
    assert topic_node_id(label) == f"topic:{slugify_label(label)}"
    assert slugify_label(label) != graph_id_utils._sorted_topic_slug(label)


def test_an_exception_matches_on_the_plain_slug_so_case_and_hyphens_fold() -> None:
    assert topic_node_id("Machine-Learning") == "topic:machine-learning"
    assert topic_node_id("  MACHINE learning ") == "topic:machine-learning"
    assert topic_node_id("machine learning (ML)") == "topic:learning-machine-ml"


@pytest.mark.parametrize("pair", [p["labels"] for p in _GOLDEN["pairs"] if p["verdict"] == "wrong"])
def test_every_pair_judged_wrong_mints_two_ids(pair: list[str]) -> None:
    a, b = pair
    assert topic_node_id(a) != topic_node_id(b)


def test_a_pair_left_to_the_operator_still_shares_one_id() -> None:
    asked = [p["labels"] for p in _GOLDEN["pairs"] if p["verdict"] == "ask"]
    assert len(asked) == 3
    assert all(topic_node_id(a) == topic_node_id(b) for a, b in asked)


def test_spelling_variants_still_share_one_id() -> None:
    assert topic_node_id("visceral fat") == "topic:fat-visceral"
    assert topic_node_id("ai in education") == topic_node_id("ai education")
    assert canonical_topic_slug("learning machine") == "learning-machine"


def test_load_refuses_an_entry_whose_plain_slug_is_its_sorted_slug() -> None:
    with pytest.raises(ValueError, match="learning machine"):
        load_topic_mint_exceptions(["machine learning", "learning machine"])


def test_load_refuses_an_entry_with_no_slug() -> None:
    with pytest.raises(ValueError):
        load_topic_mint_exceptions(["   "])


def test_the_helper_mints_from_the_whole_label_not_a_capped_one() -> None:
    # GI never capped the label it minted from and KG capped it at 500; the helper is GI's, so a
    # word sorted to the front from past character 500 still decides the id.
    long_label = "zebra " * 90 + "aardvark"
    assert topic_node_id(long_label) == f"topic:{canonical_topic_slug(long_label)}"
    assert topic_node_id(long_label).startswith("topic:aardvark-")


def test_an_accented_label_mints_the_id_of_its_unaccented_spelling() -> None:
    # Mint 3: the sorted slug folded accents only after splitting on them, so "schrödinger"
    # became the two words "schr" and "dinger" and sorted apart from "schrodinger".
    assert topic_node_id("schrödinger equation") == topic_node_id("schrodinger equation")
    assert topic_node_id("schrödinger equation") == "topic:equation-schrodinger"
    assert topic_node_id("el niño") == "topic:el-nino"
    assert topic_node_id("café culture") == "topic:cafe-culture"


def test_an_exception_still_matches_its_accented_spelling() -> None:
    assert topic_node_id("Machine Léarning") == "topic:machine-learning"


@pytest.mark.parametrize(
    "label",
    sorted(lab for lab in _GOLDEN["ids"] if lab.isascii()),
)
def test_a_label_without_accents_mints_what_mint_2_minted(label: str) -> None:
    assert graph_id_utils._fold_accents(label) == label
    assert topic_node_id(label) == _GOLDEN["ids"][label]
