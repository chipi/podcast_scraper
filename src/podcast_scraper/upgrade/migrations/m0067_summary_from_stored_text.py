"""0067: one episode's summary, recovered from its own stored text (Workbench walk finding 3).

"In Moscow's Shadows 274" (``Buzzsprout-20227990``) was summarised as
``{"title": ..., "bullet", "bullet", ...`` with no ``"bullets": [`` key, cut off mid-bullet. The
parser's strict-contract guard did not know that shape (fixed in a70d26377), so the whole raw object
was stored as the episode's one bullet, its summary text and its short summary.

A frozen list of one entry (method D13), with its deciding evidence: the stored text's sha256, and
which of its quoted strings are the points. String 0 is the ``title`` key and 1 the title, cut off
mid-phrase; 2 to 7 are six complete points, each ending with a full stop; 8 ends mid-sentence
right before ``]`` and ``}``. The six become the bullets. The title, the summary text and the short
summary are removed: the stored evidence holds no whole title and no short-summary paragraph (on
every other served episode ``summary_short`` is a paragraph of its own, never the bullets joined).
Change record: ``docs/wip/changes/0067_summary_from_stored_text.md``.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import content_items
from podcast_scraper.upgrade.rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0067_summary_from_stored_text"
NATURAL_ID = "Buzzsprout-20227990"
STORED_SHA256 = "234d2d591dae2c96e5a2fad6994958bf169b23078b35c0c06bbdbfc3910b77e3"
#: The quoted strings of the stored text that are whole points, by position.
POINTS = range(2, 8)
SUMMARY_KEYS = ("summary_title", "summary_bullets", "summary_text", "summary_short")
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


def points_of(stored: str) -> List[str]:
    """The six points of the stored text: its quoted strings at :data:`POINTS`, decoded and
    stripped."""
    strings = [json.loads(s) for s in _JSON_STRING.findall(stored)]
    return [strings[i].strip() for i in POINTS]


def _recovered(attrs: Dict[str, Any], points: List[str]) -> Dict[str, Any]:
    out = {k: v for k, v in attrs.items() if k not in SUMMARY_KEYS}
    out["summary_bullets"] = points
    return out


def _item_id(conn: Connection) -> Optional[int]:
    found = conn.execute(
        select(content_items.c.item_id).where(content_items.c.natural_id == NATURAL_ID)
    ).scalar_one_or_none()
    return None if found is None else int(found)


class SummaryFromStoredTextMigration(RowMigration):
    """0067: the six points of one episode's stored summary text become its bullets."""

    id = MIGRATION_ID
    # One above Common's 0066 (2.8.16).
    to_version = "2.8.17"
    description = "Recover one episode's summary points from its stored raw summary text"

    def __init__(self) -> None:
        self._expected: Optional[Tuple[int, Dict[str, Any]]] = None

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Write the six points, or nothing if the row already holds them; refuse any other text."""
        self._expected = None
        item_id = _item_id(ctx.conn)
        if item_id is None:
            raise RowsRefused(f"{self.id}: item_missing: no content item {NATURAL_ID}")
        row = ctx.rows.get("content_items", item_id=item_id) or {}
        attrs = dict(row.get("type_attrs") or {})
        bullets = attrs.get("summary_bullets") or []
        stored = bullets[0] if len(bullets) == 1 and isinstance(bullets[0], str) else None
        if (
            stored is not None
            and hashlib.sha256(stored.encode("utf-8")).hexdigest() == STORED_SHA256
        ):
            after = _recovered(attrs, points_of(stored))
            ctx.rows.update("content_items", {"item_id": item_id}, {"type_attrs": after})
            self._expected = (item_id, after)
            return RowResult(
                message=f"{NATURAL_ID}: 6 summary points recovered from its stored text",
                counts={"recovered": 1, "already_recovered": 0},
            )
        if len(bullets) == len(POINTS) and not any(k in attrs for k in SUMMARY_KEYS[2:]):
            return RowResult(
                message=f"{NATURAL_ID}: already holds its summary points; nothing written",
                counts={"recovered": 0, "already_recovered": 1},
            )
        raise RowsRefused(
            f"{self.id}: text_differs: {NATURAL_ID}'s stored summary is not the text this "
            "migration was written for; nothing written"
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: the row holds exactly the type_attrs the apply wrote."""
        if self._expected is None:
            return True, "nothing written"
        item_id, after = self._expected
        attrs = conn.execute(
            select(content_items.c.type_attrs).where(content_items.c.item_id == item_id)
        ).scalar_one()
        if dict(attrs or {}) != after:
            return False, f"content_items {item_id}: type_attrs not as written"
        return True, f"content_items {item_id}: 6 bullets, no title, text or short summary"
