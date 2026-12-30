"""The column values of a corpus database ``entities`` row (CRFC-005 §3.3).

The one place a written id becomes a row: the KG importer, the GI importer and the identity
importer all call :func:`entity_row`, so a written id has the same row whichever importer reaches
it first (each inserts on ``natural_id`` and leaves an existing row as it is). Reads no file and no
database. ``canonical_id`` is not here: the ``entities_canonical_default`` trigger makes a new row
its own canonical, and only the identity import repoints it.

What each column comes from:

- ``natural_id``: the written id as written (``person:jane-doe``), the id every artifact and
  route carries; it is never rewritten.
- ``type``: the written id's prefix as written (``person``, ``org``, ``topic``, ``object``), the
  key the ``(type, normalized_label)`` lookup filters by.
- ``placeholder``: a person whose id and label are an unresolved diarization voice
  (``graph_id_utils.is_unresolved_speaker_placeholder``, the one test every ranking and attribution
  that asks "is this a corpus-identified person?" reads this column for), else false.
- ``filler``: a topic whose label is conversational boilerplate (``kg.filters.is_filler_topic`` on
  its label and id), else false. Both are set here once and never rewritten: the label they judge is
  the one the row keeps.
- ``label``: the name the caller read for the id, unchanged.
- ``normalized_label``: :func:`normalized_label`, the exact-lookup key of entity resolution today
  (Common's ``stages.identity.resolver._norm``, which ``resolve_entity`` matches names with;
  ``search.corpus_search._normalize_kg_surface_text`` gives the same result). Common's tests check
  that the two agree.
"""

from __future__ import annotations

from typing import Any

from podcast_scraper.graph_id_utils import is_unresolved_speaker_placeholder
from podcast_scraper.kg.filters import is_filler_topic

#: The identity scope of each entity type (corpus_0005's ``_SCOPES``): the identity tables' column,
#: not an ``entities`` one (the type decides it).
SCOPES = {"person": "person", "org": "organisation", "topic": "topic", "object": "object"}


class NotAnEntity(ValueError):
    """The id is not a written entity id, or there is no label for it."""


def entity_type(written_id: str) -> str:
    """The written id's prefix; :class:`NotAnEntity` for an id of no entity type."""
    prefix, sep, rest = str(written_id).partition(":")
    if not sep or not rest or prefix not in SCOPES:
        raise NotAnEntity(f"{written_id!r} is not a written entity id")
    return prefix


def is_reference_id(written_id: str) -> bool:
    """A dataset's id for a thing, ``object:{scheme}:{key}``. The ids made from a text are
    ``object:{slug}``, and a slug holds no colon."""
    prefix, _, rest = str(written_id).partition(":")
    return prefix == "object" and ":" in rest


def normalized_label(label: str) -> str:
    """Lowercase, whitespace collapsed: the key an exact name lookup matches on."""
    return " ".join(str(label).lower().split())


def entity_row(written_id: str, label: str, slug: str | None = None) -> dict[str, Any]:
    """The ``entities`` row of a written id named ``label``. ``slug`` is a KG topic node's plain
    slug: since CADR-003 the id is word-sorted, and only the plain slug shows a cut label, so
    ``filler`` is decided on it (``kg.filters.topic_evidence_slug``). For what an item states: a
    dataset's id (:func:`is_reference_id`) is refused, since an item that wrote one would serve the
    dataset's thing past the dataset's rule. :func:`reference_entity_row` is the loader's."""
    if is_reference_id(written_id):
        raise NotAnEntity(f"{written_id!r} is an id only a dataset gives")
    return _row(written_id, label, slug)


def reference_entity_row(written_id: str, label: str) -> dict[str, Any]:
    """The ``entities`` row of a thing a dataset states. Only ``db.knowledge_store`` writes it, and
    a trigger on the table refuses it from anyone else."""
    if not is_reference_id(written_id):
        raise NotAnEntity(f"{written_id!r} is not a dataset's id")
    return _row(written_id, label, None)


def _row(written_id: str, label: str, slug: str | None) -> dict[str, Any]:
    kind = entity_type(written_id)
    if not str(label or "").strip():
        raise NotAnEntity(f"{written_id!r} has no label")
    return {
        "natural_id": written_id,
        "type": kind,
        "label": label,
        "normalized_label": normalized_label(label),
        "placeholder": kind == "person" and is_unresolved_speaker_placeholder(written_id, label),
        "filler": kind == "topic" and is_filler_topic(label, slug or written_id),
    }


#: The keys of a KG node's properties that an item's ``item_nodes`` row does not keep (corpus_0027):
#: the written id holds the slug (unless it differs from the id's tail, see
#: :func:`stored_node_props`) and ``person_roles`` holds a person's role in the item. A node's
#: ``label`` stays (it is the item's own spelling, which differs from the entity's on 1,049 nodes
#: of the drill database); its ``name`` stays only where it differs from it.
DERIVED_NODE_PROPS = ("role", "slug")


def stored_node_props(props: Any, written_id: str = "") -> dict[str, Any]:
    """The node properties an ``item_nodes`` row stores: those of ``props`` that no other row
    holds (:data:`DERIVED_NODE_PROPS` removed, and ``name`` where it repeats ``label``).

    A topic's ``slug`` stays when it is not ``written_id``'s tail: since CADR-003 the id is the
    label's word-sorted slug and ``slug`` its plain one, the only place a cut label's lost words
    are kept (``kg.filters.topic_evidence_slug``)."""
    if not isinstance(props, dict):
        return {}
    kept = {key: value for key, value in props.items() if key not in DERIVED_NODE_PROPS}
    slug = props.get("slug")
    if slug and slug != written_id.partition(":")[2]:
        kept["slug"] = slug
    if "label" in kept and kept.get("name") == kept["label"]:
        del kept["name"]
    return kept
