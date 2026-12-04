"""A topic node's rebuilt ``slug`` is its natural id's tail, and an id with no ``kind:`` prefix is
its own slug, not an IndexError; the digest's pill cap is the rule's one constant (review of #2721,
item 10)."""

from __future__ import annotations

import pytest

from podcast_scraper.db.artifacts_from_rows import kg_node_properties

pytestmark = pytest.mark.unit


def test_a_topic_slug_is_its_ids_tail_and_an_unprefixed_id_is_its_own() -> None:
    assert kg_node_properties("topic", "topic:ai-safety", {"label": "AI"}, None) == {
        "label": "AI",
        "slug": "ai-safety",
    }
    assert kg_node_properties("topic", "ai-safety", None, None) == {"slug": "ai-safety"}


def test_the_digest_pill_cap_is_the_rules() -> None:
    from podcast_scraper.db import intents
    from podcast_scraper.server import cil_digest_topics

    assert not hasattr(cil_digest_topics, "CIL_TOPIC_PILL_CAP")
    assert cil_digest_topics.TOPIC_PILL_CAP is intents.TOPIC_PILL_CAP


def test_a_plain_slug_that_is_not_the_ids_tail_is_stored_and_read_back() -> None:
    """CADR-003: the id is the label's word-sorted slug, ``slug`` its plain one. The plain slug is
    the cut label's only record of its lost words, so ``item_nodes`` keeps it and the rebuild
    returns it, not the id's tail."""
    from podcast_scraper.db.corpus_entities import stored_node_props

    props = {"label": "Trust in the age of AI", "slug": "trust-in-the-age-of-ai-and-the-role"}
    stored = stored_node_props(props, "topic:age-ai-role-trust")
    assert stored == props
    assert kg_node_properties("topic", "topic:age-ai-role-trust", stored, None) == props
    same = {"label": "AI safety", "slug": "ai-safety"}
    assert stored_node_props(same, "topic:ai-safety") == {"label": "AI safety"}
