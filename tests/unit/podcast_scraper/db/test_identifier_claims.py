"""The identifiers an item's organisations state become claims when its graph is imported
(RFC-142, I4): one per organisation, identifier and item, replaced when the item is imported
again."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Dict, List

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import Connection

from podcast_scraper import content_types as ct
from podcast_scraper.db.corpus_writer import write_kg
from podcast_scraper.db.importers.corpus_kg import import_kg
from podcast_scraper.db.schema import content_items, entities, entity_identifier_claims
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
