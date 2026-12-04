"""KG mints GI's topic id, so one label has one id in both layers (CADR-003 decision 1)."""

from __future__ import annotations

from typing import Any

import pytest

from podcast_scraper.graph_id_utils import topic_node_id
from podcast_scraper.kg.pipeline import build_artifact

pytestmark = [pytest.mark.unit]


def _topics(labels: list[str]) -> list[dict[str, Any]]:
    payload = build_artifact(
        episode_id="ep-1",
        transcript_text="a transcript",
        podcast_id="show-1",
        episode_title="Ep",
        prefilled_partial={"topics": [{"label": lab} for lab in labels], "entities": []},
    )
    return [n for n in payload["nodes"] if n["type"] == "Topic"]


def test_a_kg_topic_carries_the_id_gi_mints_for_its_label() -> None:
    (node,) = _topics(["Visceral Fat"])
    assert node["id"] == topic_node_id("Visceral Fat") == "topic:fat-visceral"
    assert node["properties"]["label"] == "visceral fat"
    # The plain slug stays on the node: it keeps the label's words in order, which the filler
    # check's truncation test reads (kg/filters._label_was_truncated).
    assert node["properties"]["slug"] == "visceral-fat"


def test_an_exception_label_keeps_its_plain_id_in_kg() -> None:
    (node,) = _topics(["machine learning"])
    assert node["id"] == "topic:machine-learning"


def test_two_labels_of_one_episode_on_one_id_make_one_node_and_the_second_is_an_alias() -> None:
    nodes = _topics(["ai in education", "AI education", "ai and education", "health"])
    assert [n["id"] for n in nodes] == ["topic:ai-education", "topic:health"]
    first = nodes[0]["properties"]
    assert first["label"] == "ai in education"
    assert first["aliases"] == ["ai education", "ai and education"]
    assert "aliases" not in nodes[1]["properties"]


def test_the_same_label_twice_records_no_alias() -> None:
    (node,) = _topics(["health", "Health "])
    assert "aliases" not in node["properties"]
