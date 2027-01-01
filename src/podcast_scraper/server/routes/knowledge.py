"""What datasets state, for Studio: the declared types, the datasets, a search and an entity's
relationships.

- ``GET /api/knowledge/types``: every declared entity type and relationship type, with its meaning.
- ``GET /api/knowledge/datasets``: the datasets loaded, with release, licence and what is shown.
- ``GET /api/knowledge/entities?q=&entity_type=``: entities by name, alias or public number.
- ``GET /api/knowledge/facts?q=``: the relationships that carry the words they rest on.
- ``GET /api/knowledge/entity?id=``: one entity, its neighbours and the relationships between
  them, each with the datasets that state it. 404 when no dataset that may be shown states it.

Only datasets an operator cleared are read (``db.knowledge``).
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["knowledge"])


def _read(fn: Any) -> Any:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        return fn(conn)


@router.get("/knowledge/types")
def knowledge_types(_viewer: Viewer = Depends(operator_viewer)) -> dict[str, Any]:
    """The registry: what each kind and link type is, and what it is not."""
    from podcast_scraper.db.knowledge import SAME_NAME, SAME_NUMBER
    from podcast_scraper.knowledge_types import registry

    found = registry()
    return {
        "entity_types": [
            {
                "name": t.name,
                "label": t.label,
                "plural": t.plural,
                "definition": t.definition,
                "is_not": t.is_not,
                "event": t.harmful,
                "core": t.core,
            }
            for t in found.entity_types.values()
        ],
        "relationship_types": [
            {
                "name": t.name,
                "label": t.label,
                "inverse_label": t.inverse_label,
                "definition": t.definition,
                "is_not": t.is_not,
                "strikes": t.bears_on,
                "core": t.core,
            }
            for t in found.relationship_types.values()
        ]
        + [
            {
                "name": SAME_NUMBER,
                "label": "has the same number or address as",
                "inverse_label": "has the same number or address as",
                "definition": "Two datasets give both one public number, or one web address, "
                "and the stored joins do not take them for one.",
                "is_not": "A statement of either dataset, or a word that the two are one.",
                "strikes": False,
            },
            {
                "name": "potentially_affects",
                # The words are the rule's, as the ontology declares it.
                "label": found.rules["exposure"].says,
                "inverse_label": "is potentially affected by",
                "definition": "Derived by the exposure rule: a dataset says that they depend on "
                "what the event affects, on who provides it, or on a kind it is of.",
                "is_not": "A statement of any dataset, or a word that anybody was affected.",
                "strikes": False,
            },
            {
                "name": SAME_NAME,
                "label": "has the same name as",
                "inverse_label": "has the same name as",
                "definition": "Two datasets use one name for both, or give it as another name, "
                "and the stored joins do not take them for one.",
                "is_not": "A word that the two are one: look before you take them for it.",
                "strikes": False,
            },
        ],
    }


@router.get("/knowledge/datasets")
def knowledge_datasets(_viewer: Viewer = Depends(operator_viewer)) -> dict[str, Any]:
    """The inventory of what is loaded."""
    from podcast_scraper.db import knowledge

    return {"datasets": _read(knowledge.dataset_list)}


@router.get("/knowledge/entities")
def knowledge_entities(
    q: str = Query(min_length=2, max_length=200),
    entity_type: Optional[str] = Query(default=None, max_length=100),
    limit: int = Query(default=20, ge=1, le=50),
    _viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """Things whose name, alias or number matches ``q``."""
    from podcast_scraper.db import knowledge

    return {
        "entities": _read(
            lambda conn: knowledge.find(conn, q, entity_type=entity_type, limit=limit)
        )
    }


@router.get("/knowledge/possibly")
def knowledge_possibly(
    id: str = Query(min_length=1, max_length=1200),
    _viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """The catalogued entities that the entity ``id``, found in a text, may be, by its own name
    and type: a suggestion, not a join."""
    from podcast_scraper.db import knowledge

    return {"entities": _read(lambda conn: knowledge.possibly(conn, id))}


@router.get("/knowledge/facts")
def knowledge_facts(
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=100_000),
    _viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """The links that carry the words they rest on."""
    from podcast_scraper.db import knowledge

    out: dict[str, Any] = _read(lambda c: knowledge.facts(c, q=q, limit=limit, offset=offset))
    return out


@router.get("/knowledge/entity")
def knowledge_entity(
    id: str = Query(min_length=1, max_length=1200),
    per_group: int = Query(default=12, ge=1, le=200),
    _viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """One thing with its neighbours."""
    from podcast_scraper.db import knowledge

    found = _read(lambda conn: knowledge.neighbourhood(conn, id, per_group=per_group))
    if found is None:
        raise HTTPException(status_code=404, detail="no dataset that may be shown states this")
    out: dict[str, Any] = found
    return out
