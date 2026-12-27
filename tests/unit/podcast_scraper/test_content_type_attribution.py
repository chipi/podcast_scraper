"""The Public reader of ``ContentType.attribution`` (#2830): ``content_types.attributed_entity``
names the entity a written item's text is attributed to, from its type's hook, and a timed type
may not declare one."""

from __future__ import annotations

import dataclasses
from typing import Any, List, Optional, Tuple

import pytest

from podcast_scraper import content_types as ct
from podcast_scraper.db.corpus_keys import NEWS_ARTICLE
from podcast_scraper.extensions import Extension, use_extensions

pytestmark = pytest.mark.unit

FILINGS = "test_attributed_filing"
TRANSPORT = ct.Transport(name="test_attributed_api", list_items=lambda source, cursor: ([], cursor))
CONN = object()


def _filing(**kw: Any) -> ct.ContentType:
    return ct.ContentType(
        name=FILINGS,
        id_scheme="item",
        stage_profile=ct.StageProfile(name="text", stages=frozenset({"summary", "kg"})),
        default_transport=TRANSPORT.name,
        source_kind="report",
        text_shape=ct.WRITTEN,
        document_kinds=("primary",),
        keeps_versions=True,
        **kw,
    )


def _installed(ctype: ct.ContentType) -> Any:
    return use_extensions(
        [Extension(name="filings", content_types=lambda: [ctype], transports=lambda: [TRANSPORT])]
    )


def test_a_written_types_hook_names_the_entity() -> None:
    calls: List[Tuple[Any, int]] = []

    def issuer(conn: Any, item_id: int) -> Optional[str]:
        calls.append((conn, item_id))
        return "org:issuer" if item_id == 7 else None

    with _installed(_filing(attribution=issuer)):
        assert ct.attributed_entity(CONN, FILINGS, 7) == "org:issuer"
        assert ct.attributed_entity(CONN, FILINGS, 8) is None
    assert calls == [(CONN, 7), (CONN, 8)]


def test_a_type_with_no_hook_names_none() -> None:
    with _installed(_filing()):
        assert ct.attributed_entity(CONN, FILINGS, 7) is None


def test_a_type_nothing_registers_names_none() -> None:
    assert ct.attributed_entity(CONN, "test_no_such_type", 7) is None


@pytest.mark.parametrize("name", [ct.PODCAST_EPISODE, NEWS_ARTICLE])
def test_podcast_and_news_declare_no_hook_and_name_none(name: str) -> None:
    assert ct.registry()[0][name].attribution is None
    assert ct.attributed_entity(CONN, name, 7) is None


def test_a_timed_type_declaring_a_hook_is_refused() -> None:
    with pytest.raises(ct.RegistryError, match="attribution"):
        dataclasses.replace(_filing(), text_shape=ct.TIMED, attribution=lambda c, i: None)


def test_a_hook_with_no_text_shape_is_refused() -> None:
    with pytest.raises(ct.RegistryError, match="attribution"):
        dataclasses.replace(
            _filing(), text_shape="", document_kinds=(), attribution=lambda c, i: None
        )
