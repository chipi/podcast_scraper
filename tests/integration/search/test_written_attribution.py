"""A written type's search hit serves who its text is attributed to (#2830): the entity its type's
``attribution`` hook names, as its canonical's written id, shown label and type, under the
viewer's rule for entity labels (``intents.shown_labels_of``)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest
from sqlalchemy import insert, select, update
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")

from podcast_scraper import content_types as ct  # noqa: E402
from podcast_scraper.db.schema import content_items, entities, sources  # noqa: E402
from podcast_scraper.db.viewer import Viewer  # noqa: E402
from podcast_scraper.search.hybrid_search import lance_index_dir  # noqa: E402
from podcast_scraper.search.two_tier_rows import build_two_tier_index_from_rows  # noqa: E402
from podcast_scraper.server.routes import search as search_route  # noqa: E402
from tests.integration.search.test_written_index import (  # noqa: E402,F401
    _corpus,
    _Embed,
    _filing,
    _installed,
    engine,
    FILINGS,
)
from tests.integration.search.test_written_search import MODEL, served_from  # noqa: E402,F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401

Hook = Callable[[Any, int], Optional[str]]


def _type(hook: Optional[Hook]) -> ct.ContentType:
    return dataclasses.replace(
        _filing(part=ct.written_index_part, searchable=True), attribution=hook
    )


def _by_item(names: Dict[str, Optional[str]]) -> Hook:
    """A hook naming, per item natural id, an entity's written id."""

    def hook(conn: Any, item_id: int) -> Optional[str]:
        natural = conn.execute(
            select(content_items.c.natural_id).where(content_items.c.item_id == item_id)
        ).scalar_one()
        return names.get(natural)

    return hook


def _entity(eng: Engine, natural: str, kind: str, label: str, canonical: int = 0) -> int:
    with eng.begin() as c:
        entity_id = c.execute(
            insert(entities)
            .values(
                natural_id=natural,
                type=kind,
                label=label,
                normalized_label=label.lower(),
                canonical_id=canonical,
            )
            .returning(entities.c.entity_id)
        ).scalar_one()
        if not canonical:
            c.execute(
                update(entities)
                .where(entities.c.entity_id == entity_id)
                .values(canonical_id=entity_id)
            )
    return int(entity_id)


def _served(
    eng: Engine,
    root: Path,
    hook: Optional[Hook],
    viewer: Viewer = Viewer.ADMIN,
    public: bool = False,
) -> Dict[str, Any]:
    ctype = _type(hook)
    with _installed(ctype):
        _corpus(eng, root)
        if public:
            with eng.begin() as c:
                c.execute(update(sources).values(audience="public"))
                c.execute(update(content_items).values(audience="public"))
        build_two_tier_index_from_rows(root, lance_index_dir(root), engine=eng, embed=_Embed())
        hits: List[Any] = []
        for q in ("Interest", "Energy"):
            hits += search_route._written_hits(root, q, FILINGS, 5, None, MODEL, viewer=viewer)
    out: Dict[str, Any] = {}
    for hit in hits:
        assert hit.written_item is not None
        got = hit.written_item.attributed_to
        out[hit.written_item.item_id] = None if got is None else got.model_dump()
    return out


def test_the_hit_serves_the_entity_its_type_names(
    served_from: Engine, tmp_path: Path  # noqa: F811
) -> None:
    _entity(served_from, "org:issuer-a", "org", "Issuer A")
    hook = _by_item({f"item:{FILINGS}:1": "org:issuer-a"})
    served = _served(served_from, tmp_path, hook)
    assert served[f"item:{FILINGS}:1"] == {
        "entity_id": "org:issuer-a",
        "label": "Issuer A",
        "type": "org",
    }
    assert served[f"item:{FILINGS}:2"] is None


def test_an_alias_is_served_as_its_canonical(
    served_from: Engine, tmp_path: Path  # noqa: F811
) -> None:
    canonical = _entity(served_from, "org:issuer-b", "org", "Issuer B")
    _entity(served_from, "org:issuer-b-inc", "org", "Issuer B Inc", canonical=canonical)
    hook = _by_item({f"item:{FILINGS}:1": "org:issuer-b-inc"})
    served = _served(served_from, tmp_path, hook)
    assert served[f"item:{FILINGS}:1"] == {
        "entity_id": "org:issuer-b",
        "label": "Issuer B",
        "type": "org",
    }


def test_an_entity_with_no_row_serves_none(
    served_from: Engine, tmp_path: Path  # noqa: F811
) -> None:
    hook = _by_item({f"item:{FILINGS}:1": "org:nowhere"})
    served = _served(served_from, tmp_path, hook)
    assert served[f"item:{FILINGS}:1"] is None


def test_a_type_with_no_hook_serves_none(served_from: Engine, tmp_path: Path) -> None:  # noqa: F811
    served = _served(served_from, tmp_path, None)
    assert served and all(v is None for v in served.values())


@pytest.mark.parametrize(
    "named, shown", [("org:regulator", True), ("org:issuer-c", False)], ids=["carried", "not"]
)
def test_the_public_is_served_only_an_entity_a_shown_item_carries(
    served_from: Engine,  # noqa: F811
    tmp_path: Path,
    named: str,
    shown: bool,
) -> None:
    # org:regulator is a node of both filings' KG; org:issuer-c no item carries.
    _entity(served_from, "org:issuer-c", "org", "Issuer C")
    hook = _by_item({f"item:{FILINGS}:1": named})
    served = _served(served_from, tmp_path, hook, viewer=Viewer.PUBLIC, public=True)
    got = served[f"item:{FILINGS}:1"]
    if shown:
        assert got is not None and (got["entity_id"], got["label"]) == (named, "A regulator")
    else:
        assert got is None
