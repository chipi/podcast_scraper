"""A content type declares its documents (#2830, ADR-190): the kinds its items use, how their text
is cut, whether a changed body keeps the old version, and whether its insights are served. The
corpus writes only what a registered type declares, and podcast and news declare what the fixed
lists said before."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper import content_types as ct
from podcast_scraper.db.corpus_writer import keeps_versions, sync_documents
from podcast_scraper.db.importers.corpus_documents import (
    DocumentRefused,
    served_document,
    TranscriptFile,
)
from podcast_scraper.db.schema import documents, segments
from podcast_scraper.extensions import Extension, use_extensions
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, conn, url  # noqa: F401

FILINGS = "test_filing"
TRANSPORT = ct.Transport(name="test_filings_api", list_items=lambda source, cursor: ([], cursor))


def _filing(**declared: Any) -> ct.ContentType:
    fields: dict[str, Any] = {
        "text_shape": ct.WRITTEN,
        "document_kinds": ("primary", "attachment"),
        "keeps_versions": True,
        **declared,
    }
    return ct.ContentType(
        name=FILINGS,
        id_scheme="item",
        stage_profile=ct.StageProfile(name="text", stages=frozenset({"summary", "kg"})),
        default_transport=TRANSPORT.name,
        source_kind="test",
        **fields,
    )


def _installed(ctype: ct.ContentType) -> Any:
    return use_extensions(
        [Extension(name="filings", content_types=lambda: [ctype], transports=lambda: [TRANSPORT])]
    )


def _file(tmp_path: Path, name: str, body: str) -> TranscriptFile:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return TranscriptFile(path=path, variant="raw", segments_path=None)


def test_podcast_and_news_declare_what_the_fixed_lists_said() -> None:
    """The lists the declaration replaces, as they stood: the served-GI types
    (``intents.GI_CONTENT_TYPES``, ``episode_gi``'s catalog read), the document kinds (the
    ``documents_kind_check``) and the version policy (``corpus_writer.DOCUMENT_VERSIONS``)."""
    with use_extensions([]):
        assert ct.gi_content_types() == ("podcast_episode", "news_article")
        assert ct.document_kinds() == frozenset({"transcript", "article"})
        types = ct.registry()[0]
    policy = {name: t.keeps_versions for name, t in types.items()}
    assert policy == {"podcast_episode": False, "news_article": True}
    # A module's type declares its own kind of document, and it is known when the module is.
    assert "analysis" in ct.document_kinds()
    assert types["podcast_episode"].text_shape == ct.TIMED
    assert types["news_article"].text_shape == ct.WRITTEN


def test_a_registered_type_s_declared_documents_are_written_and_read_back(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """A type an extension registers, declaring ``primary`` and ``attachment``: one item holds a
    document of each, cut as written text (paragraphs, untimed), read back with their kinds."""
    with _installed(_filing()):
        item = _item(conn, _source(conn), content_type=FILINGS)
        primary = sync_documents(
            conn,
            item,
            [_file(tmp_path, "primary.txt", "First paragraph.\n\nSecond paragraph.\n")],
            change_kind="updated",
            kind="primary",
        )
        attachment = sync_documents(
            conn,
            item,
            [_file(tmp_path, "attachment.txt", "An exhibit.\n")],
            change_kind="updated",
            kind="attachment",
        )
        assert keeps_versions(conn, item) is True
        assert ct.document_kinds() >= {"primary", "attachment"}
    rows = conn.execute(
        select(documents.c.kind, documents.c.document_id).where(documents.c.item_id == item)
    ).all()
    assert sorted(kind for kind, _ in rows) == ["attachment", "primary"]
    assert served_document(conn, item, "primary", "raw") is not None
    assert served_document(conn, item, "attachment", "raw") is not None
    cut = conn.execute(
        select(segments.c.text, segments.c.start_ms)
        .where(segments.c.document_id == primary[0].document_id)
        .order_by(segments.c.seq)
    ).all()
    assert [(text.strip(), start) for text, start in cut] == [
        ("First paragraph.", None),
        ("Second paragraph.", None),
    ]
    assert attachment[0].segments == 1
    conn.rollback()


def test_a_kind_the_item_s_type_does_not_declare_is_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The rows no longer restrict the kind (corpus_0039), so the writer does: a kind another
    type declares is refused too, and nothing is written."""
    with _installed(_filing()):
        item = _item(conn, _source(conn), content_type=FILINGS)
        for kind in ("transcript", "exhibit"):
            with pytest.raises(DocumentRefused, match="declares no"):
                sync_documents(
                    conn,
                    item,
                    [_file(tmp_path, "body.txt", "Words.\n")],
                    change_kind="updated",
                    kind=kind,
                )
    assert conn.execute(select(documents).where(documents.c.item_id == item)).first() is None
    conn.rollback()


def test_a_type_that_states_no_version_policy_is_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    with _installed(_filing(keeps_versions=None)):
        item = _item(conn, _source(conn), content_type=FILINGS)
        with pytest.raises(DocumentRefused, match="states no document version policy"):
            sync_documents(
                conn,
                item,
                [_file(tmp_path, "primary.txt", "Words.\n")],
                change_kind="updated",
                kind="primary",
            )
    conn.rollback()


def test_an_item_of_a_type_nothing_registers_is_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    with use_extensions([]):
        item = _item(conn, _source(conn), content_type=FILINGS)
        with pytest.raises(DocumentRefused, match="is not registered"):
            sync_documents(
                conn,
                item,
                [_file(tmp_path, "primary.txt", "Words.\n")],
                change_kind="updated",
                kind="primary",
            )
    conn.rollback()


def test_a_type_that_serves_gi_joins_the_served_lists_and_one_that_does_not_stays_out() -> None:
    with _installed(_filing(serves_gi=True)):
        assert ct.gi_content_types() == ("podcast_episode", "news_article", FILINGS)
    with _installed(_filing()):
        assert ct.gi_content_types() == ("podcast_episode", "news_article")


@pytest.mark.parametrize(
    "declared, refusal",
    [
        ({"text_shape": "spoken"}, "text_shape"),
        ({"text_shape": ""}, "declared together"),
        ({"document_kinds": ()}, "declared together"),
        ({"document_kinds": ("primary", "primary")}, "named twice"),
        (
            {"text_shape": "", "document_kinds": (), "serves_gi": True},
            "serves_gi with no document kind",
        ),
        (
            {"index_spec": ct.IndexSpec(document_kinds=("exhibit",), searchable=True)},
            "does not declare",
        ),
    ],
)
def test_a_declaration_that_contradicts_itself_is_refused(
    declared: dict[str, Any], refusal: str
) -> None:
    with pytest.raises(ct.RegistryError, match=refusal):
        _filing(**declared)
