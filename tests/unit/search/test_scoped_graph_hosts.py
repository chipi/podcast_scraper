"""A scoped graph's people are what the whole graph's host reconciliation made of them.

``scoped_graph.assemble`` builds the graph of a few items and applies ``HostFacts``, the outcome of
``CorpusGraph._reconcile_feed_hosts`` over every item (``host_facts_of``), in place of reconciling
those items alone. The oracle is ``CorpusGraph.build`` over the whole corpus, the files of the
network-feed show of ``test_host_reconciliation_repro``: Katie Martin hosts u1, u2 and u3 but is
named in u1 and u2 only, u3 holds her voice as ``SPEAKER_03``, and u4 adds a host "Twitter" who
never speaks. A scope of u3 alone holds no Katie at all; a scope of u4 holds Twitter.

These KG files carry speech as ``STATES`` edges; the KG rebuilt from rows carries none, and the
facts read speech from the GI speakers instead, so here the speakers are the ``STATES`` people."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from podcast_scraper.search import relational_queries as rq
from podcast_scraper.search.corpus_graph import CorpusGraph
from podcast_scraper.search.scoped_graph import assemble, host_facts_of, HostFacts
from tests.integration.search.test_host_reconciliation_repro import _kg, _kg_with_noise_host

pytestmark = pytest.mark.unit


def _docs() -> Dict[str, Dict[str, Any]]:
    return {
        "u1": _kg(
            "u1", "person:katie-martin", "Katie Martin", guest_id="person:rob", guest_name="Rob"
        ),
        "u2": _kg(
            "u2", "person:katie-martin", "Katie Martin", guest_id="person:ana", guest_name="Ana"
        ),
        "u3": _kg("u3", "person:speaker-03", "SPEAKER_03", guest_id="person:sam", guest_name="Sam"),
        "u4": _kg_with_noise_host("u4"),
    }


def _whole(tmp_path: Path) -> CorpusGraph:
    for name, doc in _docs().items():
        (tmp_path / f"{name}.kg.json").write_text(json.dumps(doc))
    return CorpusGraph.build(tmp_path, derive_speaker_links=True, reconcile_hosts=True)


def _facts() -> HostFacts:
    docs = list(_docs().values())
    names = {
        n["id"]: n["properties"]["name"]
        for doc in docs
        for n in doc["nodes"]
        if n["type"] == "Person"
    }
    # A speaker's GI node carries their shown name; a raw label is never a speaker on rows
    # (``shown_quote_speakers``), so the voice keeps its KG name, as the whole build's does.
    speakers = {
        str(e["from"]): names[e["from"]]
        for doc in docs
        for e in doc["edges"]
        if e["type"] == "STATES" and names[e["from"]] != "SPEAKER_03"
    }
    return host_facts_of(docs, speakers, None)


def _scoped(names: List[str], facts: HostFacts) -> CorpusGraph:
    return assemble(
        [_docs()[n] for n in names],
        [],
        identity_map=None,
        people=None,
        topic_spellings={},
        derive_speaker_links=True,
        facts=facts,
    )


def _assert_as_whole(scoped: CorpusGraph, whole: CorpusGraph) -> None:
    """Every node of the scoped graph is the whole graph's: its type, what a relational answer
    shows of it, its host payload, and each of its edges."""
    for nid, node in scoped._nodes.items():
        other = whole.get_node(nid)
        assert other is not None, nid
        assert node.type == other.type, nid
        assert rq._project(node) == rq._project(other), nid
        for key in ("role", "host_demoted_reason", "recurring_host_note"):
            assert node.payload.get(key) == other.payload.get(key), (nid, key)
        assert set(scoped._typed_adj.get(nid, [])) <= set(whole._typed_adj.get(nid, [])), nid


def test_a_voice_merged_into_a_host_outside_the_scope_is_that_host_named(tmp_path: Path) -> None:
    whole, facts = _whole(tmp_path), _facts()
    assert facts.merges == {"person:speaker-03": "person:katie-martin"}

    scoped = _scoped(["u3"], facts)

    assert scoped.get_node("person:speaker-03") is None
    katie = scoped.get_node("person:katie-martin")
    assert katie is not None
    assert (katie.payload.get("name"), katie.payload.get("role")) == ("Katie Martin", "host")
    assert "episode:u3" in scoped.neighbors("person:katie-martin")
    _assert_as_whole(scoped, whole)
    assert [n.id for n in rq.positions_of(scoped, "person:katie-martin")] == ["insight:u3h"]


def test_a_host_who_speaks_nowhere_is_demoted_in_a_scope_of_one_item(tmp_path: Path) -> None:
    whole, facts = _whole(tmp_path), _facts()

    scoped = _scoped(["u4"], facts)

    twitter = scoped.get_node("person:twitter")
    assert twitter is not None and twitter.payload.get("role") == "mentioned"
    assert scoped.get_node("person:katie-martin").payload.get("role") == "host"
    _assert_as_whole(scoped, whole)


def test_the_facts_are_the_whole_builds_reconciliation(tmp_path: Path) -> None:
    whole, facts = _whole(tmp_path), _facts()

    assert facts.demoted == frozenset({"person:twitter"})
    assert facts.notes == {}
    for nid, role in facts.roles.items():
        if nid not in facts.merges:
            assert whole.get_node(nid).payload.get("role") == role, nid


def test_without_the_facts_a_scope_reconciles_nothing() -> None:
    scoped = assemble(
        [_docs()["u3"]],
        [],
        identity_map=None,
        people=None,
        topic_spellings={},
        derive_speaker_links=True,
        facts=None,
    )

    assert scoped.get_node("person:speaker-03") is not None
    assert scoped.get_node("person:katie-martin") is None


def test_a_voice_the_show_cannot_name_carries_the_whole_shows_note_in_a_scope_of_one_item(
    tmp_path: Path,
) -> None:
    docs = {
        "u3": _kg("u3", "person:speaker-03", "SPEAKER_03", guest_id="person:sam", guest_name="Sam"),
        "u5": _kg("u5", "person:speaker-03", "SPEAKER_03", guest_id="person:ana", guest_name="Ana"),
    }
    for name, doc in docs.items():
        (tmp_path / f"{name}.kg.json").write_text(json.dumps(doc))
    whole = CorpusGraph.build(tmp_path, derive_speaker_links=True, reconcile_hosts=True)
    facts = host_facts_of(list(docs.values()), {}, None)
    assert facts.notes and not facts.merges

    scoped = assemble(
        [docs["u3"]],
        [],
        identity_map=None,
        people=None,
        topic_spellings={},
        derive_speaker_links=True,
        facts=facts,
    )

    assert scoped.get_node("person:speaker-03").payload.get("recurring_host_note")
    _assert_as_whole(scoped, whole)
