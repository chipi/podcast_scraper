"""The identifiers an item's organisations state become claims when its graph is imported
(RFC-146, I4): one per organisation, identifier and item, replaced when the item is imported
again."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Dict, List

import pytest
from sqlalchemy import insert, select, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DataError, IntegrityError

from podcast_scraper import content_types as ct
from podcast_scraper.db.corpus_writer import write_kg
from podcast_scraper.db.importers.corpus_kg import import_kg, SCHEME_BYTES, VALUE_BYTES
from podcast_scraper.db.schema import (
    content_items,
    entities,
    entity_identifier_claims,
    item_nodes,
)
from podcast_scraper.extensions import Extension, load_extensions, use_extensions
from podcast_scraper.workflow.metadata_generation import _kg_v3_for_item
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, conn, url  # noqa: F401

pytestmark = pytest.mark.unit

_TYPE = "test_text_item"


def _states(identifiers: Dict[str, Any]) -> Any:
    """A type's ``kg_extend``: one organisation per written id, stating ``identifiers[id]``."""

    def extend(payload: Dict[str, Any], item: ct.ItemContext) -> Dict[str, Any]:
        added = [
            {
                "id": written,
                "type": "Organization",
                "properties": {"name": written.partition(":")[2], "identifiers": stated},
            }
            for written, stated in identifiers.items()
        ]
        return {**payload, "nodes": [*payload["nodes"], *added]}

    return extend


def _type(identifiers: Dict[str, Any]) -> ct.ContentType:
    return ct.ContentType(
        name=_TYPE,
        id_scheme="item",
        stage_profile=ct.StageProfile(name="text", stages=frozenset({"kg"})),
        default_transport=ct.RSS_ENCLOSURE,
        source_kind="test",
        kg_extend=_states(identifiers),
    )


@pytest.fixture
def probe() -> Iterator[None]:
    """One extension, ``probe``, that registers the test type."""
    ext = Extension(name="probe", content_types=lambda: [_type({})])
    with use_extensions([*load_extensions(), ext]):
        yield


def _kg(identifiers: Dict[str, Any]) -> Dict[str, Any]:
    """The test type's KG 3.0 artifact, as the metadata stage builds and validates it."""
    item = ct.ItemContext(
        content_type=_type(identifiers),
        item_id="item:test_text_item:1",
        source_id="source:test",
        transport=ct.RSS_ENCLOSURE,
    )
    v2 = {
        "nodes": [{"id": "episode:1", "type": "Episode", "properties": {"title": "t"}}],
        "edges": [],
        "extraction": {"model_version": "provider:test", "extracted_at": "2026-12-01T00:00:00Z"},
    }
    return _kg_v3_for_item(
        v2,
        item,
        item_title="t",
        item_url=None,
        source_title="s",
        source_url=None,
        document_ref="body.txt",
    )


def _hand_made(*nodes: Dict[str, Any]) -> Dict[str, Any]:
    """A KG 3.0 file as the importer may find it: nothing has validated it."""
    return {"schema_version": "3.0", "nodes": list(nodes), "edges": []}


def _node(written: str, type_: str = "Organization", **props: Any) -> Dict[str, Any]:
    return {"id": written, "type": type_, "properties": {"name": written, **props}}


def _stated(*pairs: tuple) -> List[Dict[str, str]]:
    return [{"scheme": scheme, "value": value} for scheme, value in pairs]


def _new_item(db: Connection, n: str = "1", content_type: str = _TYPE) -> int:
    source = _source(db, f"source:{n}", content_type=content_type)
    return _item(db, source, n, content_type=content_type)


def _write(db: Connection, item: int, kg: Dict[str, Any], content_type: str = _TYPE) -> None:
    import_kg(db, item, kg, published_at=None, content_type=content_type)


def _claims(db: Connection) -> List[tuple]:
    return sorted(
        tuple(row)
        for row in db.execute(
            select(
                entities.c.natural_id,
                entity_identifier_claims.c.scheme,
                entity_identifier_claims.c.value,
                content_items.c.natural_id,
                entity_identifier_claims.c.extension,
            ).select_from(
                entity_identifier_claims.join(entities).join(
                    content_items,
                    content_items.c.item_id == entity_identifier_claims.c.item_id,
                )
            )
        )
    )


def test_an_extension_types_identifier_is_a_claim_of_its_entity_item_and_extension(
    conn: Connection, probe: None  # noqa: F811
) -> None:
    _write(conn, _new_item(conn), _kg({"org:acme": _stated(("reg", "001"), ("web", "a.test"))}))

    assert _claims(conn) == [
        ("org:acme", "reg", "001", "item:1", "probe"),
        ("org:acme", "web", "a.test", "item:1", "probe"),
    ]


def test_the_same_item_imported_twice_holds_each_claim_once(
    conn: Connection, probe: None  # noqa: F811
) -> None:
    item = _new_item(conn)
    kg = _kg({"org:acme": _stated(("reg", "1"), ("reg", "1"))})

    _write(conn, item, kg)
    _write(conn, item, kg)

    assert _claims(conn) == [("org:acme", "reg", "1", "item:1", "probe")]


def test_an_item_imported_again_replaces_its_claims_and_leaves_another_items(
    conn: Connection, probe: None  # noqa: F811
) -> None:
    first, second = _new_item(conn), _new_item(conn, "2")
    _write(conn, first, _kg({"org:acme": _stated(("reg", "1")), "org:gone": _stated(("reg", "9"))}))
    _write(conn, second, _kg({"org:acme": _stated(("reg", "1"))}))

    _write(conn, first, _kg({"org:acme": _stated(("reg", "2"))}))

    assert _claims(conn) == [
        ("org:acme", "reg", "1", "item:2", "probe"),
        ("org:acme", "reg", "2", "item:1", "probe"),
    ]
    _write(conn, first, _kg({}))
    assert _claims(conn) == [("org:acme", "reg", "1", "item:2", "probe")]


def test_two_written_ids_stating_one_identifier_each_keep_their_claim(
    conn: Connection, probe: None  # noqa: F811
) -> None:
    stated = _stated(("reg", "1"))

    _write(conn, _new_item(conn), _kg({"org:acme": stated, "org:acme-corp": stated}))

    assert [c[:3] for c in _claims(conn)] == [
        ("org:acme", "reg", "1"),
        ("org:acme-corp", "reg", "1"),
    ]


@pytest.mark.parametrize(
    "malformed",
    [
        "reg:1",
        ["reg:1"],
        [{"scheme": "reg"}],
        [{"value": "1"}],
        [{"scheme": "", "value": "1"}],
        [{"scheme": "reg", "value": ""}],
        [{"scheme": "reg", "value": 1}],
        [{"scheme": "reg", "value": "1", "note": "x"}],
        [{"scheme": "reg", "value": "x" * 2000}],
        [{"scheme": "s" * 200, "value": "1"}],
        [{"scheme": "reg", "value": "é" * 600}],  # 600 characters, 1,200 bytes
    ],
)
def test_a_malformed_identifier_is_dropped_and_logged_and_the_item_is_imported(
    conn: Connection,  # noqa: F811
    probe: None,
    malformed: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    item = _new_item(conn)
    kg = _hand_made(
        _node("org:acme", identifiers=malformed),
        _node("org:good", identifiers=_stated(("reg", "2"))),
    )
    with caplog.at_level(logging.WARNING):
        _write(conn, item, kg)

    assert _claims(conn) == [("org:good", "reg", "2", "item:1", "probe")]
    assert "org:acme" in caplog.text


def _props(db: Connection, written: str) -> Dict[str, Any]:
    """The node's own properties as ``item_nodes`` holds them."""
    props: Dict[str, Any] = db.execute(
        select(item_nodes.c.props)
        .select_from(item_nodes.join(entities, entities.c.entity_id == item_nodes.c.entity_id))
        .where(entities.c.natural_id == written)
    ).scalar_one()
    return props


@pytest.mark.parametrize(
    "nul",
    [
        {"scheme": "reg", "value": "1\x002"},
        {"scheme": "re\x00g", "value": "1"},
        {"scheme": "reg", "value": "1", "note": "\x00"},
        {"scheme": "reg", "value": "1", "\x00": "note"},
        "reg:\x001",
    ],
)
def test_an_identifier_holding_a_nul_is_dropped_from_the_node_and_the_claims(
    conn: Connection,  # noqa: F811
    probe: None,
    nul: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    kept, also = {"scheme": "reg", "value": "2"}, {"scheme": "web", "value": "a.test"}
    node = _node("org:acme", identifiers=[kept, nul, also], description="d")

    with caplog.at_level(logging.WARNING):
        _write(conn, _new_item(conn), _hand_made(node))

    assert [c[1:3] for c in _claims(conn)] == [("reg", "2"), ("web", "a.test")]
    assert _props(conn, "org:acme") == {
        "name": "org:acme",
        "identifiers": [kept, also],
        "description": "d",
    }
    assert caplog.text.count("malformed identifier of org:acme dropped") == 1
    assert node["properties"]["identifiers"] == [kept, nul, also], "the caller's graph is read only"


def test_identifiers_that_are_no_list_and_hold_a_nul_are_dropped_whole(
    conn: Connection, probe: None  # noqa: F811
) -> None:
    _write(
        conn,
        _new_item(conn),
        _hand_made(_node("org:acme", identifiers="reg:\x00", description="d")),
    )

    assert _claims(conn) == []
    assert _props(conn, "org:acme") == {"name": "org:acme", "description": "d"}


@pytest.mark.parametrize(
    "node",
    [
        _node("org:acme", description="a\x00b"),
        _node("person:jane", "Person", identifiers=_stated(("reg", "1\x00"))),
    ],
)
def test_a_nul_elsewhere_in_a_node_still_fails_the_item(
    conn: Connection, probe: None, node: Dict[str, Any]  # noqa: F811
) -> None:
    item = _new_item(conn)

    with pytest.raises(DataError):
        _write(conn, item, _hand_made(node))


@pytest.mark.parametrize(
    "scheme,value",
    [("s" * (SCHEME_BYTES + 1), "1"), ("reg", "é" * (VALUE_BYTES // 2) + "x")],
)
def test_the_table_refuses_what_the_import_drops_for_its_length(
    conn: Connection, scheme: str, value: str  # noqa: F811
) -> None:
    item = _new_item(conn)
    _write(conn, item, _hand_made(_node("org:acme")))
    entity = conn.execute(select(entities.c.entity_id)).scalar_one()

    with pytest.raises(IntegrityError, match="entity_identifier_claims_bytes_check"):
        conn.execute(
            insert(entity_identifier_claims).values(
                entity_id=entity, scheme=scheme, value=value, item_id=item
            )
        )


def test_the_longest_scheme_and_value_the_import_takes_are_stored(
    conn: Connection, probe: None  # noqa: F811
) -> None:
    longest = ("s" * SCHEME_BYTES, "é" * (VALUE_BYTES // 2))

    _write(conn, _new_item(conn), _hand_made(_node("org:a", identifiers=_stated(longest))))

    assert [c[1:3] for c in _claims(conn)] == [longest]


def test_a_value_is_stored_as_stated(conn: Connection, probe: None) -> None:  # noqa: F811
    _write(conn, _new_item(conn), _hand_made(_node("org:a", identifiers=_stated(("CIK", " 007 ")))))

    assert [c[1:3] for c in _claims(conn)] == [("CIK", " 007 ")]


def test_only_organisations_state_claims(conn: Connection, probe: None) -> None:  # noqa: F811
    stated = _stated(("reg", "1"))
    kg = _hand_made(
        _node("person:jane", "Person", identifiers=stated),
        _node("topic:tax", "Topic", identifiers=stated),
        _node("object:car", "Object", identifiers=stated),
    )

    _write(conn, _new_item(conn), kg)

    assert _claims(conn) == []


def test_a_claim_of_the_platforms_own_type_names_no_extension(
    conn: Connection, probe: None  # noqa: F811
) -> None:
    item = _new_item(conn, content_type="news_article")

    _write(
        conn, item, _hand_made(_node("org:a", identifiers=_stated(("reg", "1")))), "news_article"
    )

    assert _claims(conn) == [("org:a", "reg", "1", "item:1", None)]


def test_an_item_whose_kg_file_is_gone_loses_its_claims(
    conn: Connection, probe: None, tmp_path: Path  # noqa: F811
) -> None:
    item = _new_item(conn)
    _write(conn, item, _kg({"org:acme": _stated(("reg", "1"))}))
    row = {"published_at": None, "content_type": _TYPE}

    write_kg(conn, tmp_path / "x.metadata.json", item, row)

    assert _claims(conn) == []
    assert conn.execute(text("SELECT count(*) FROM corpus.item_nodes")).scalar_one() == 0
