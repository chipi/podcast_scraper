"""What datasets state, for Studio: the declared types, the datasets, a search and an entity's
relationships.

- ``GET /api/knowledge/types``: every declared entity type and relationship type, with its meaning.
- ``GET /api/knowledge/datasets``: the datasets loaded, with release, licence and what is shown.
- ``GET /api/knowledge/entities?q=&entity_type=``: entities by name, alias or public number.
- ``GET /api/knowledge/facts?q=``: the relationships that carry the words they rest on.

One entity with its neighbours is not served here: it is the graph engine's reference layer
(``GET /api/graph/presets/slice.reference``, ``db.graph.slice_reference``).

Only datasets an operator cleared are read (``db.knowledge``).
"""

from __future__ import annotations

import base64
import hashlib
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["knowledge"])


def _read(fn: Any) -> Any:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        return fn(conn)


def _properties(found: Any, type_name: str) -> list[dict[str, str]]:
    """The properties an entity or a relationship of this type may carry, as its module and the
    core declare them: what a surface needs to show one without a list of its own."""
    return [
        {"name": p.name, "label": p.label, "kind": p.kind, "definition": p.definition}
        for p in found.properties_of(type_name)
    ]


def _icon(look: Any) -> tuple[str, bytes]:
    """An icon's file and the hash it is asked for by: its content names it, so a surface keeps
    it for good and asks again only for another picture. The hash is stored with the look when
    its file was read; a look that was loaded with its picture written out has it worked out."""
    raw = base64.b64decode(look.icon_data)
    return look.icon_sha or hashlib.sha256(raw).hexdigest(), raw


def _look(look: Any) -> Optional[dict[str, Any]]:
    """How a type is drawn, as its module declares it, for a surface that keeps no table of
    looks. An icon of lines or on a disc comes as its drawing, which the surface colours; one
    that is complete in itself is asked for at ``/api/knowledge/icons/<id>``, its hash."""
    if look is None:
        return None
    out: dict[str, Any] = {
        k: v
        for k, v in (
            ("colour", look.colour),
            ("border", look.border),
            ("shape", look.shape),
            ("size", look.size),
        )
        if v
    }
    if look.icon_data:
        sha, raw = _icon(look)
        icon: dict[str, Any] = {"form": look.icon_form, "media": look.icon_media, "sha": sha}
        if look.icon_disc:
            icon["disc"] = look.icon_disc
        if look.icon_credit:
            icon["credit"] = look.icon_credit
        if look.icon_media == "image/svg+xml":
            icon["svg"] = raw.decode("utf-8", "replace")
        out["icon"] = icon
    return out


@router.get("/knowledge/icons/{id}")
def knowledge_icon(id: str, _viewer: Viewer = Depends(operator_viewer)) -> Response:
    """The file of an icon that a loaded module declares. Its id is the hash of its content."""
    from podcast_scraper.knowledge_types import registry

    found = registry()
    for look in (*found.looks.values(), *found.looks_by_id):
        if look.icon_data and (look.icon_sha or _icon(look)[0]) == id:
            return Response(
                content=_icon(look)[1],
                media_type=look.icon_media,
                headers={
                    # Named by its content: another picture has another address.
                    "Cache-Control": "private, max-age=31536000, immutable",
                    # A drawing is shown as a picture and nothing in it is run.
                    "Content-Security-Policy": (
                        "default-src 'none'; style-src 'unsafe-inline'; sandbox; "
                        "form-action 'none'"
                    ),
                    "X-Content-Type-Options": "nosniff",
                },
            )
    raise HTTPException(status_code=404, detail="no loaded module declares this icon")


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
                "properties": _properties(found, t.name),
                "look": _look(found.looks.get(t.name)),
            }
            for t in found.entity_types.values()
        ],
        # The look of an entity by the beginning of its id, the longest beginning first: a
        # source's own types, each with its publisher's icon.
        "looks_by_id": [
            {"id_prefix": look.id_prefix, **(_look(look) or {})} for look in found.looks_by_id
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
                "properties": _properties(found, t.name),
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
