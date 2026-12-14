"""0078 — each news item states its source's stored title (batch 3 item 25, on rows).

Before 2026-12-11 the writer titled a news item's source from the item's own link host, so 331 items
of the Hacker News source store ``github.com``, ``openai.com`` and the like as
``source_attrs.title``. The catalog shows an item's show from that key (``catalog_rows.py``), and
``corpus_writer.merge_source`` would rename the source to one of them if the newer items stopped
being served. Today's writer states the source's title, which the source row already holds.

The rule: a ``news_article`` item whose ``source_attrs`` title is distinct from its source's
``sources.title`` gets that title; no other key or column is written. The items it selects must be
exactly the shipped list (``upgrade/lists/0078_news_items_source_title.json``, measured on prod's
2026-12-11 state), each with its listed source and title, or the run is refused before it writes.
Undo restores the receipts. Record: ``docs/wip/changes/0078_news_items_source_title.md``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Set, Tuple

from sqlalchemy import and_, func, select
from sqlalchemy.engine import Connection

from ...db.corpus_keys import NEWS_ARTICLE
from ...db.corpus_rows import merge_source_attrs, newest_key
from ...db.schema import content_items, sources
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0078_news_items_source_title"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

#: ``{item natural id: (source natural id, title)}``.
Listed = Dict[str, Tuple[str, str]]


def load_list(path: Path = LIST_FILE) -> Listed:
    """The measured list, ``{item: (source, title)}``."""
    return parse_list(path.read_bytes())


def parse_list(raw: bytes) -> Listed:
    """The measured list from the file's bytes, so a caller can hash exactly what it parsed."""
    data = json.loads(raw.decode("utf-8"))
    out: Listed = {}
    for entry in data["items"]:
        item = str(entry["item"])
        if item in out:
            raise RowsRefused(f"{MIGRATION_ID}: {item} is listed twice")
        out[item] = (str(entry["source"]), str(entry["title"]))
    return out


def _distinct_title() -> Any:
    return and_(
        content_items.c.content_type == NEWS_ARTICLE,
        content_items.c.source_attrs["title"].astext.is_distinct_from(sources.c.title),
    )


def _selected(conn: Connection) -> Any:
    return conn.execute(
        select(
            content_items.c.item_id,
            content_items.c.natural_id,
            content_items.c.served,
            content_items.c.source_attrs,
            content_items.c.source_id,
            sources.c.natural_id.label("source"),
            sources.c.title.label("source_title"),
        )
        .select_from(content_items.join(sources, sources.c.source_id == content_items.c.source_id))
        .where(_distinct_title())
        .order_by(content_items.c.natural_id)
    ).all()


def _differences(selected: Listed, listed: Listed) -> str:
    missing = sorted(set(listed) - set(selected))
    extra = sorted(set(selected) - set(listed))
    other = sorted(i for i in set(selected) & set(listed) if selected[i] != listed[i])
    parts = [
        f"{name} {len(ids)} (e.g. {ids[:3]})"
        for name, ids in (
            ("listed, not selected", missing),
            ("selected, not listed", extra),
            ("source or title not the listed one", other),
        )
        if ids
    ]
    return "; ".join(parts)


class NewsItemsSourceTitleMigration(RowMigration):
    """0078: each news item's ``source_attrs`` title, as its source row holds it."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0077.
    to_version = "2.8.28"
    description = "Set each news item's stated source title to its source's stored title"

    list_file: Path = LIST_FILE

    def __init__(self) -> None:
        self._expected: Dict[int, Dict[str, Any]] = {}
        self._sources: Set[int] = set()

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Write the title on every selected item; refused unless the selection is the list."""
        raw = self.list_file.read_bytes()
        listed = parse_list(raw)
        rows = _selected(ctx.conn)
        selected: Listed = {r.natural_id: (r.source, r.source_title) for r in rows}
        differ = _differences(selected, listed)
        if differ:
            raise RowsRefused(
                f"{self.id}: the items the rule selects are not the measured list "
                f"({len(selected)} selected, {len(listed)} listed): {differ}"
            )
        self._expected, self._sources = {}, set()
        counts = {"selected": len(rows), "written": 0, "served": 0, "sources": 0}
        for r in rows:
            wanted = {**(r.source_attrs or {}), "title": r.source_title}
            self._expected[int(r.item_id)] = wanted
            self._sources.add(int(r.source_id))
            if ctx.rows.update(
                "content_items", {"item_id": int(r.item_id)}, {"source_attrs": wanted}
            ):
                counts["written"] += 1
                counts["served"] += 1 if r.served > 0 else 0
        counts["sources"] = len(self._sources)
        return RowResult(
            message=(
                f"{counts['written']} news item(s) of {counts['sources']} source(s) given their "
                f"source's title ({counts['served']} served), as listed in {self.list_file.name} "
                f"sha256 {hashlib.sha256(raw).hexdigest()}"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: each written item holds exactly what was written, no news
        item's title is distinct from its source's, and each touched source's served items, newest
        first, merge to the source's own title."""
        held = (
            dict(
                conn.execute(
                    select(content_items.c.item_id, content_items.c.source_attrs).where(
                        content_items.c.item_id.in_(list(self._expected))
                    )
                ).all()
            )
            if self._expected
            else {}
        )
        bad = sorted(i for i, want in self._expected.items() if held.get(i) != want)
        if bad:
            return False, f"{len(bad)} item(s) not as written (e.g. {bad[:3]})"
        left = conn.execute(
            select(func.count())
            .select_from(
                content_items.join(sources, sources.c.source_id == content_items.c.source_id)
            )
            .where(_distinct_title())
        ).scalar_one()
        if left:
            return False, f"{left} news item(s) still state a title not their source's"
        for source_id in sorted(self._sources):
            title = conn.execute(
                select(sources.c.title).where(sources.c.source_id == source_id)
            ).scalar_one()
            served = conn.execute(
                select(
                    content_items.c.published_at,
                    content_items.c.natural_id,
                    content_items.c.source_attrs,
                ).where(and_(content_items.c.source_id == source_id, content_items.c.served > 0))
            ).all()
            ordered = sorted(served, key=lambda r: newest_key(r[0], r[1]), reverse=True)
            merged = merge_source_attrs(r[2] for r in ordered).get("title") if ordered else title
            if merged != title:
                return False, f"source {source_id}: its items merge to {merged!r}, not {title!r}"
        return True, (
            f"{len(self._expected)} item(s) hold their source's title, other keys unchanged; "
            f"{len(self._sources)} source(s) merge to their own title"
        )
