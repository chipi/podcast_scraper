"""Read the transcripts of chosen shows for facts and store them (RFC-150 §2).

Nothing runs by itself: a run names its method, its shows and its budget, and says so when the
text may leave the operator's machines.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import httpx
from sqlalchemy import select
from sqlalchemy.engine import Engine

from podcast_scraper.db import facts as store
from podcast_scraper.db.fk_free import fk_free
from podcast_scraper.db.graph import _served
from podcast_scraper.db.schema import content_items, sources
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.facts.methods import Chat, Method
from podcast_scraper.facts.reading import BudgetReached, check, find, Meter, UnreadableAnswer

logger = logging.getLogger(__name__)


class NotAllowed(Exception):
    """The run asks for something that its settings do not allow."""


@dataclass
class RunReport:
    """What one run did. ``items`` counts by outcome: ``read``, ``read before``, ``no text``,
    ``unreadable``, ``changed`` or ``failed``."""

    items: Counter[str] = field(default_factory=Counter)
    counts: Counter[str] = field(default_factory=Counter)
    spent_usd: float = 0.0
    stopped: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        """The report as plain values."""
        return {
            "items": dict(self.items),
            "facts": dict(self.counts),
            "spent_usd": round(self.spent_usd, 4),
            "stopped": self.stopped,
        }


def _items(engine: Engine, shows: Sequence[str], language: str) -> list[int]:
    """The served items of the shows, newest first. One in another language is not read; one whose
    language is not known is, as elsewhere in the pipeline."""
    c, s = fk_free(content_items).alias("c"), fk_free(sources).alias("s")
    with engine.connect() as conn:
        known = set(
            conn.execute(select(s.c.natural_id).where(s.c.natural_id.in_(list(shows)))).scalars()
        )
        missing = sorted(set(shows) - known)
        if missing:
            raise NotAllowed(f"no such show: {', '.join(missing)}")
        rows = conn.execute(
            select(c.c.item_id, c.c.language)
            .join(s, s.c.source_id == c.c.source_id)
            .where(s.c.natural_id.in_(list(shows)), _served(c, Viewer.ADMIN))
            .order_by(c.c.published_at.desc().nulls_last(), c.c.item_id.desc())
        ).all()
    return [int(r.item_id) for r in rows if (r.language or language).split("-")[0] == language]


def run(
    engine: Engine,
    name: str,
    method: Method,
    shows: Sequence[str],
    *,
    budget_usd: float,
    max_items: int,
    allow_outside: bool = False,
    connect: Callable[..., Any] = Chat,
) -> RunReport:
    """Read up to ``max_items`` items that ``name`` has not read, and store each one's facts in its
    own transaction. No connection is held while a model answers."""
    if not shows:
        raise NotAllowed("name the shows to read")
    if method.outside and not allow_outside:
        raise NotAllowed(f"{name} sends the text to an outside provider; allow it for this run")
    finder, checker = (
        Meter(
            chat := connect(spec),
            getattr(chat, "model", spec.model),
            spec.usd_in,
            spec.usd_out,
            budget_usd,
            spec.max_tokens,
        )
        for spec in (method.finder, method.checker)
    )
    report = RunReport()
    if method.asks_configured:
        # Another model under the same settings is another method: what it read is its own.
        name = f"{name}@{finder.model}"
    for item_id in _items(engine, shows, method.language):
        if report.items["read"] >= max_items:
            report.stopped = f"{max_items} items read"
            break
        with engine.connect() as conn:
            body = store.load_body(conn, item_id)
            before = body is not None and store.is_read(conn, body, name)
        if body is None or before:
            report.items["read before" if before else "no text"] += 1
            continue
        try:
            finder.limit_usd = budget_usd - checker.spent_usd
            found = find(
                body.text,
                body.show,
                finder,
                per_request=method.per_request,
                careful=method.careful,
                workers=method.finder.workers,
            )
            checker.limit_usd = budget_usd - finder.spent_usd
            reading = check(
                found,
                body.text,
                body.show,
                checker,
                workers=method.checker.workers,
                careful=method.check == "careful",
            )
            if method.proposes:
                reading = reading.proposed()
            with engine.begin() as conn:
                store.write_reading(conn, body, name, reading)
        except BudgetReached as exc:
            report.stopped = f"the budget: {exc}"
            break
        except UnreadableAnswer as exc:
            logger.warning("facts: item %s: %s", item_id, exc)
            report.items["unreadable"] += 1
        except store.BodyChanged as exc:
            logger.warning("facts: %s", exc)
            report.items["changed"] += 1
        except httpx.HTTPError as exc:
            # A provider that is down fails every item: stop, and leave the rest for the next run.
            report.items["failed"] += 1
            report.stopped = f"the provider: {type(exc).__name__}"
            break
        else:
            report.items["read"] += 1
            report.counts.update(reading.counts)
    report.spent_usd = finder.spent_usd + checker.spent_usd
    return report
