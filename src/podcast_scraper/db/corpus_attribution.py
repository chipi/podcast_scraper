"""An insight's attribution, ``STATED_BY``, kept in ``insight_attribution`` (CRFC-004 §1).

The rule is the one every reader uses (plan row 22 H1, row 16's decision; it replaces
``GI_4.0.md``'s strict majority, which disagreed with ``topic_speakers``' first quote and the
speaker filters' any quote): the person who speaks the insight's first current supporting quote
that names one, counted by its ``canonical_id`` (:func:`podcast_scraper.db.graph.first_speaker`).
A quote with no person, or whose person's shown label is a raw diarization label, is passed over,
as Common's ``insights_from_gi`` passes it over; an insight none of whose quotes names a person
gives no row. The shown label is the published identity build's, so the whole-corpus run at an
identity publish keeps the rule current.

The derivation reads only stored rows, so it runs in the caller's transaction: per item from every
evidence writer for the items it touched, and for the whole corpus when an identity build is
published (:func:`derive_attribution` with ``item_ids`` ``None``).
"""

from __future__ import annotations

from typing import Optional, Sequence

from sqlalchemy import delete, insert, select
from sqlalchemy.engine import Connection

from podcast_scraper.db.graph import first_speaker
from podcast_scraper.db.schema import insight_attribution, insights


def derive_attribution(conn: Connection, item_ids: Optional[Sequence[int]] = None) -> int:
    """Rewrite the attribution of ``item_ids``' insights, or of every insight when ``None``.

    Returns the number of rows written.
    """
    if item_ids is not None and not item_ids:
        return 0
    wipe = delete(insight_attribution)
    if item_ids is not None:
        wipe = wipe.where(insight_attribution.c.item_id.in_(list(item_ids)))
    conn.execute(wipe)

    who = first_speaker(insights).label("person_id")
    found = select(insights.c.insight_id, who, insights.c.item_id)
    if item_ids is not None:
        found = found.where(insights.c.item_id.in_(list(item_ids)))
    named = found.subquery("named")
    written = conn.execute(
        insert(insight_attribution)
        .from_select(
            ["insight_id", "person_id", "item_id"],
            select(named.c.insight_id, named.c.person_id, named.c.item_id).where(
                named.c.person_id.is_not(None)
            ),
        )
        .returning(insight_attribution.c.insight_id)
    )
    return len(written.all())
