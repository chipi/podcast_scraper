"""A scoped graph derives the person-to-insight ``STATES`` links.

``scoped_graph.assemble`` builds the graph of a few items; with ``derive_speaker_links`` it adds the
person-stated-insight shortcut (person, a quote they spoke, the insight it supports) that
``positions_of`` reads. The served integration test cannot see it: the app-validation corpus holds
no quotes or insights without Common's insight stage, so there is nothing to derive there."""

from __future__ import annotations

import pytest

from podcast_scraper.search import relational_queries as rq
from podcast_scraper.search.scoped_graph import assemble
from tests.unit.search.test_corpus_graph import _GI, _KG

pytestmark = pytest.mark.unit


def _scoped(*, derive_speaker_links: bool):
    return assemble(
        [_KG],
        [_GI],
        identity_map=None,
        people=None,
        topic_spellings={},
        derive_speaker_links=derive_speaker_links,
        facts=None,
    )


def test_a_scoped_graph_states_the_insight_its_speakers_quote_supports() -> None:
    # _GI: quote:q1 is SPOKEN_BY person:alice and supports insight:i1.
    assert [n.id for n in rq.positions_of(_scoped(derive_speaker_links=True), "person:alice")] == [
        "insight:i1"
    ]
    assert rq.positions_of(_scoped(derive_speaker_links=False), "person:alice") == []
