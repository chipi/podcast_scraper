"""The reference layer of the graph engine (``slice.reference``): catalogued entities and what
datasets state of them, answered as a graph slice. Every test rolls back."""

from __future__ import annotations

from dataclasses import replace

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper import extensions, knowledge_types as kt, ontology
from podcast_scraper.db import graph, knowledge
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_knowledge import (  # noqa: F401
    _load,
    _release,
    _show,
    _thing,
    _uses,
    A,
    B,
    conn,
    FIRST,
    OTHER,
)

pytestmark = pytest.mark.unit


def test_a_catalogued_entity_is_a_slice_of_the_graph(conn: Connection) -> None:  # noqa: F811
    _load(conn, FIRST)
    _show(conn)
    got = graph.slice_reference(conn, A.natural_id)
    assert got["format"] == graph.FORMAT and got["preset"] == "slice.reference"
    assert got["seed"] == A.natural_id and got["unknown_seeds"] == []
    assert got["params"] == {"node": A.natural_id, "per_group": 12}
    assert isinstance(got["corpus_revision"], int)
    assert got["items"] == [] and got["groups"] == []
    nodes = {n["id"]: n for n in got["nodes"]}
    assert set(nodes) == {f"object:test:{k}" for k in "abcd"}
    head = nodes[A.natural_id]
    assert head["type"] == "Object" and head["entity_type"] == "security.technique"
    assert head["label"] == "a" and head["retired"] is False
    assert [s["dataset"] for s in head["sources"]] == ["Catalogue"]
    # What the engine answers is what the catalogue's reader reads, in the engine's form.
    read = knowledge.neighbourhood(conn, A.natural_id)
    assert read is not None
    assert [(e["type"], e["from"], e["to"]) for e in got["edges"]] == [
        (e["type"], e["from"], e["to"]) for e in read["edges"]
    ]
    assert {e["to"] for e in got["edges"]} == {f"object:test:{k}" for k in "bcd"}
    assert got["truncated"] == {"reasons": [], "fanout_capped": [], "groups_left": []}


def test_an_edges_class_is_what_its_relationship_type_declares(
    conn: Connection,  # noqa: F811
) -> None:
    """No edge of the layer is a constant of the engine: the ontology says what each is."""
    number = (("mitre-attack", "T9999"),)
    _load(conn, _release([replace(A, identifiers=number), B], [_uses("a", "b")]))
    _load(conn, _release([_thing("x", identifiers=number)]), spec=OTHER)
    _show(conn)
    _show(conn, spec=OTHER)
    got = graph.slice_reference(conn, A.natural_id)
    classes = {e["type"]: e["class"] for e in got["edges"]}
    declared = kt.registry().relationship_types["security.uses"]
    assert declared.edge_class and classes == {
        "security.uses": declared.edge_class,
        "same_number": graph.CANDIDATE,
    }
    assert "security.uses" not in graph.EDGES
    stated = next(e for e in got["edges"] if e["type"] == "security.uses")
    assert stated["weight"] == 1 and [s["dataset"] for s in stated["sources"]] == ["Catalogue"]


def test_a_type_loaded_since_the_ontology_was_last_read_still_says_its_class(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """A process keeps the ontology for a while. A relationship type that a module brought in
    the meantime is looked up again, so that no edge is served without its class."""
    _load(conn, FIRST)
    _show(conn)
    whole = kt.registry()
    without = replace(
        whole,
        relationship_types={
            n: t for n, t in whole.relationship_types.items() if n != "security.uses"
        },
    )
    answers = iter([without, whole])
    monkeypatch.setattr("podcast_scraper.knowledge_types.registry", lambda: next(answers))
    got = graph.slice_reference(conn, A.natural_id)
    assert {e["class"] for e in got["edges"]} == {
        whole.relationship_types["security.uses"].edge_class
    }
    ontology.forget()


def test_the_show_rule_of_a_dataset_holds_in_the_graph(conn: Connection) -> None:  # noqa: F811
    _load(conn, FIRST)
    hidden = graph.slice_reference(conn, A.natural_id)
    # A guessed id gives nothing away: no node, no label.
    assert hidden["nodes"] == [] and hidden["edges"] == [] and hidden["seed"] is None
    assert hidden["unknown_seeds"] == [A.natural_id]
    assert graph.slice_reference(conn, "object:test:nobody")["unknown_seeds"] == [
        "object:test:nobody"
    ]
    _load(conn, _release([A, B], [_uses("b", "a")]), spec=OTHER)
    _show(conn)
    shown = graph.slice_reference(conn, A.natural_id)
    assert len(shown["edges"]) == 3
    _show(conn, spec=OTHER)
    assert len(graph.slice_reference(conn, A.natural_id)["edges"]) == 4


def test_what_is_left_out_of_a_group_is_counted(conn: Connection) -> None:  # noqa: F811
    many = [_thing(f"t{n:02}") for n in range(5)]
    _load(conn, _release([A, *many], [_uses("a", t.key) for t in many]))
    _show(conn)
    got = graph.slice_reference(conn, A.natural_id, per_group=2)
    assert len(got["nodes"]) == 3
    assert got["truncated"]["reasons"] == ["per_group"]
    assert got["truncated"]["groups_left"] == [
        {"type": "security.uses", "way": "out", "entity_type": "security.technique", "count": 3}
    ]
    for bad in (0, 201, True):
        with pytest.raises(graph.BadParameter, match="per_group must be between 1 and 200"):
            graph.slice_reference(conn, A.natural_id, per_group=bad)


def test_the_catalogue_lists_the_edges_that_modules_declare() -> None:
    """A module's relationships are in the graph because its ontology module is loaded: the
    engine names none of them, and an installation without the module serves none."""
    ontology.forget()
    got = graph.reference_catalogue()
    found = kt.registry()
    assert got["preset"] == "slice.reference" and got["ontology"] == found.version
    edges = {e["type"]: e for e in got["edge_types"]}
    assert set(edges) == set(found.relationship_types)
    uses = found.relationship_types["security.uses"]
    assert edges["security.uses"] == {
        "type": "security.uses",
        "class": uses.edge_class,
        "label": uses.label,
        "inverse_label": uses.inverse_label,
        "core": uses.core,
        "from": sorted(uses.from_types),
        "to": sorted(uses.to_types),
        "module": "security",
    }
    assert {e["module"] for e in got["edge_types"]} == {"platform", "event", "security"}
    assert {t["name"]: t["module"] for t in got["entity_types"]}["product"] == "platform"
    assert got["derived_edge_types"] == [
        {
            "type": "potentially_affects",
            "class": "derived",
            "label": found.rules["exposure"].says,
            "rule": "exposure",
        }
    ]
    assert [e["type"] for e in got["candidate_edge_types"]] == ["same_name", "same_number"]
    assert got["bounds"] == {"per_group": {"default": 12, "max": 200}}
    with extensions.use_extensions([]):
        ontology.forget()
        bare = graph.reference_catalogue()
        assert {e["module"] for e in bare["edge_types"]} == {"platform"}
        assert not [e for e in bare["edge_types"] if e["type"].startswith("security.")]
    ontology.forget()
