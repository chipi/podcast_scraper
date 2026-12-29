"""A scoped graph's people are what the whole graph's host reconciliation made of them.

``scoped_graph.assemble`` builds the graph of a few items and applies ``HostFacts``, the outcome of
``CorpusGraph._reconcile_feed_hosts`` over every item (``host_facts_of``), in place of reconciling
those items alone. The oracle is ``CorpusGraph.build`` over the whole corpus, the files of the
network-feed show of ``test_host_reconciliation_repro``: one host hosts u1, u2 and u3 but is
named in u1 and u2 only, u3 holds her voice as ``SPEAKER_03``, and u4 adds a host "Twitter" who
never speaks. A scope of u3 alone holds no named host at all; a scope of u4 holds Twitter.

These KG files carry speech as ``STATES`` edges; the KG rebuilt from rows carries none, and the
facts read speech from the GI speakers instead, so here the speakers are the ``STATES`` people."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from podcast_scraper.kg.as_v3 import kg_as_v3
from podcast_scraper.search import relational_queries as rq
from podcast_scraper.search.corpus_graph import CorpusGraph
from podcast_scraper.search.scoped_graph import assemble, host_facts_of, HostFacts
from tests._corpus_graph import build_corpus_graph
from tests.integration.search.test_host_reconciliation_repro import _kg, _kg_with_noise_host

pytestmark = pytest.mark.unit


def _docs() -> Dict[str, Dict[str, Any]]:
    """The files, each read as KG 3.0: the shape the rows give the scoped graph (item 70)."""
    return {name: kg_as_v3(doc) for name, doc in _files().items()}


def _files() -> Dict[str, Dict[str, Any]]:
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
    for name, doc in _files().items():
        (tmp_path / f"{name}.kg.json").write_text(json.dumps(doc))
    return build_corpus_graph(tmp_path, derive_speaker_links=True, reconcile_hosts=True)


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
    assert scoped._nodes["person:katie-martin"].payload.get("role") == "host"
    _assert_as_whole(scoped, whole)


def test_the_facts_are_the_whole_builds_reconciliation(tmp_path: Path) -> None:
    whole, facts = _whole(tmp_path), _facts()

    assert facts.demoted == frozenset({"person:twitter"})
    assert facts.notes == {}
    for nid, role in facts.roles.items():
        if nid not in facts.merges:
            assert whole._nodes[nid].payload.get("role") == role, nid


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
    whole = build_corpus_graph(tmp_path, derive_speaker_links=True, reconcile_hosts=True)
    facts = host_facts_of([kg_as_v3(d) for d in docs.values()], {}, None)
    assert facts.notes and not facts.merges

    scoped = assemble(
        [kg_as_v3(docs["u3"])],
        [],
        identity_map=None,
        people=None,
        topic_spellings={},
        derive_speaker_links=True,
        facts=facts,
    )

    assert scoped._nodes["person:speaker-03"].payload.get("recurring_host_note")
    _assert_as_whole(scoped, whole)


def _on_show(doc: Dict[str, Any], show: str, title: str) -> Dict[str, Any]:
    """``doc`` (an episode of the fixture's own show) as an episode of another show."""
    moved: Dict[str, Any] = json.loads(json.dumps(doc).replace("podcast:quorble-signal", show))
    for node in moved["nodes"]:
        if node["id"] == show:
            node["properties"]["title"] = title
    return moved


def _quorble_signal_voice() -> Dict[str, Dict[str, Any]]:
    """Two episodes of a public show whose host voice no episode names: the show's note."""
    return {
        "u3": kg_as_v3(
            _kg("u3", "person:speaker-03", "SPEAKER_03", guest_id="person:sam", guest_name="Sam")
        ),
        "u5": kg_as_v3(
            _kg("u5", "person:speaker-03", "SPEAKER_03", guest_id="person:ana", guest_name="Ana")
        ),
    }


def _another_shows_voice() -> Dict[str, Any]:
    """An episode of another public show whose host voice has the same unnamed id."""
    doc = _kg("p1", "person:speaker-03", "SPEAKER_03", guest_id="person:lee", guest_name="Lee")
    return kg_as_v3(_on_show(doc, "podcast:other", "Other Show"))


def test_a_shows_note_is_not_put_on_another_shows_voice_after_it_is_unpublished() -> None:
    """RFC-138 §3 (database, 2026-12-12): the facts are stored, and an unpublish does not rewrite
    them. Built while that show was public, they carry its note on ``person:speaker-03``. After the
    unpublish a listener's graph of another show's episode holds that id too, and the note named
    the show in review on it."""
    facts = host_facts_of(list(_quorble_signal_voice().values()), {}, None)
    assert "Quorble Signal" in facts.notes["person:speaker-03"]

    scoped = assemble(
        [_another_shows_voice()],
        [],
        identity_map=None,
        people=None,
        topic_spellings={},
        derive_speaker_links=True,
        facts=facts,
    )

    assert not scoped._nodes["person:speaker-03"].payload.get("recurring_host_note")


def test_a_voice_two_public_shows_share_carries_neither_shows_note() -> None:
    """The whole build leaves a voice that spans shows alone (``_reconcile_feed_hosts``). Facts
    stored before the second show's episode arrived put the first show's note on it."""
    facts = host_facts_of(list(_quorble_signal_voice().values()), {}, None)

    scoped = assemble(
        [_quorble_signal_voice()["u3"], _another_shows_voice()],
        [],
        identity_map=None,
        people=None,
        topic_spellings={},
        derive_speaker_links=True,
        facts=facts,
    )

    assert not scoped._nodes["person:speaker-03"].payload.get("recurring_host_note")


def test_a_voice_merged_into_one_shows_host_stays_itself_in_another_show() -> None:
    """A merge is decided in its show: one show's SPEAKER_03 is its host, another show's is
    not."""
    facts = _facts()
    assert facts.merges == {"person:speaker-03": "person:katie-martin"}

    scoped = _scoped_of([_another_shows_voice()], facts)

    assert scoped.get_node("person:speaker-03") is not None
    assert scoped.get_node("person:katie-martin") is None


def test_a_stored_row_without_the_voices_shows_applies_no_voice_note_or_merge() -> None:
    """A row the index build wrote before the shows were recorded: a voice's note or merge
    cannot be placed, so none is applied; a named host's merge and every role still are."""
    from podcast_scraper.search.scoped_graph import host_facts_of_value, host_facts_value

    value = host_facts_value(host_facts_of(list(_quorble_signal_voice().values()), {}, None))
    value.pop("shows")
    facts = host_facts_of_value({"facts": value})

    scoped = _scoped_of([_quorble_signal_voice()["u3"]], facts)

    assert not scoped._nodes["person:speaker-03"].payload.get("recurring_host_note")


def _scoped_of(docs: List[Dict[str, Any]], facts: HostFacts) -> CorpusGraph:
    return assemble(
        docs,
        [],
        identity_map=None,
        people=None,
        topic_spellings={},
        derive_speaker_links=True,
        facts=facts,
    )


def _silent_host_episode() -> Dict[str, Any]:
    """A public show's episode whose host says nothing: her STATES edge removed."""
    doc = _kg("u1", "person:katie-martin", "Katie Martin", guest_id="person:rob", guest_name="Rob")
    doc["edges"] = [
        e
        for e in doc["edges"]
        if not (e["type"] == "STATES" and e["from"] == "person:katie-martin")
    ]
    return doc


#: Show 1 is public; show 2 is in review, where the host speaks.
_KATIE_SPEAKS_IN = {"person:katie-martin": frozenset({2}), "person:rob": frozenset({1})}


def _katie_role(facts: HostFacts, visible: frozenset) -> Any:
    scoped = assemble(
        [_silent_host_episode()],
        [],
        identity_map=None,
        people=None,
        topic_spellings={},
        derive_speaker_links=True,
        facts=facts,
        visible_sources=visible,
    )
    katie = scoped._nodes["person:katie-martin"]
    return katie.payload.get("role"), bool(katie.payload.get("host_demoted_reason"))


def test_a_host_who_speaks_only_in_a_show_in_review_is_mentioned_to_a_listener() -> None:
    """RFC-138 §3 (database, 2026-12-12): a host is demoted when they speak nowhere. Where is
    the viewer's: a listener does not see the review show she speaks in, an admin does."""
    facts = host_facts_of(
        [_silent_host_episode()],
        {"person:rob": "Rob"},
        None,
        speaker_sources=_KATIE_SPEAKS_IN,
    )

    assert _katie_role(facts, frozenset({1})) == ("mentioned", True)
    assert _katie_role(facts, frozenset({1, 2})) == ("host", False)


def test_a_host_kept_while_her_show_was_public_is_mentioned_once_it_is_unpublished() -> None:
    """The stored facts were built while show 2 was public: she spoke, so she stayed a host.
    After the unpublish a listener's graph re-decides it from the shows the listener sees."""
    facts = host_facts_of(
        [_silent_host_episode()],
        {"person:rob": "Rob", "person:katie-martin": "Katie Martin"},
        None,
        speaker_sources=_KATIE_SPEAKS_IN,
    )
    assert facts.roles["person:katie-martin"] == "host"

    assert _katie_role(facts, frozenset({1})) == ("mentioned", True)
