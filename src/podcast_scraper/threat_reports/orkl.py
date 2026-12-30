"""The ORKL transport: the newest threat reports of the library, each with its text.

ORKL (https://orkl.eu) gives a report's title, date, address and the text taken out of it through an
open API, so no page and no PDF is fetched. The day a report entered the library is its cursor:
the run moves it only past reports that were written (``workflow.text_in``). Many old reports enter
every day, so one that was published more than ``MAX_AGE_DAYS`` before is left out.
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

from ..config import DEFAULT_USER_AGENT
from ..content_types import SourceItem, Transport
from ..rss import downloader

logger = logging.getLogger(__name__)

NAME = "orkl"
PAGE = 50
#: A run looks at most this far back: 1,000 reports.
MAX_PAGES = 20
MAX_AGE_DAYS = 365
#: Reports one run takes.
MAX_ITEMS = 50
#: Below this a "text" is a page that did not load, or a title.
MIN_TEXT = 500
TIMEOUT_S = 60


class NotAnswered(RuntimeError):
    """The library gave no list of reports: the run fails, and its cursor stays."""


def _page(url: str, agent: str, number: int) -> List[Dict[str, Any]]:
    ask = {"limit": PAGE, "offset": number * PAGE, "order_by": "created_at", "order": "desc"}
    answer = downloader.fetch_url(f"{url}?{urlencode(ask)}", agent, TIMEOUT_S)
    if answer is None:
        raise NotAnswered(f"{url} did not answer")
    try:
        rows = json.loads(answer.content)["data"]
    except (ValueError, KeyError, TypeError) as exc:
        raise NotAnswered(f"{url} gave no list of reports: {exc!r}") from exc
    return [r for r in rows or [] if isinstance(r, dict)]


def _item(row: Dict[str, Any], oldest: str) -> Optional[SourceItem]:
    """The report as an item, or ``None`` when it is too old, undated or has no text to read."""
    published = str(row.get("file_creation_date") or "")
    text = str(row.get("plain_text") or "").replace("\x00", "").strip()
    title = " ".join(str(row.get("title") or "").split())
    if published < oldest or len(text) < MIN_TEXT or not title:
        return None
    where = next((str(u) for u in row.get("references") or () if str(u).startswith("http")), None)
    return SourceItem(
        item_id=str(row["sha1_hash"]),
        metadata={
            "title": title,
            "published_at": published,
            "language": str(row.get("language") or "").lower() or None,
            "author": str(row.get("authors") or "") or None,
        },
        text=text,
        url=where,
        cursor=str(row["created_at"]),
    )


def list_items(source: Any, cursor: Optional[str]) -> Tuple[List[SourceItem], Optional[str]]:
    """The reports that entered the library after ``cursor``, oldest first, so that the run's cap
    takes them in their order; without one the newest, newest first."""
    url = str(getattr(source, "url", "") or "")
    agent = str(getattr(source, "user_agent", None) or DEFAULT_USER_AGENT)
    oldest = (date.today() - timedelta(days=MAX_AGE_DAYS)).isoformat()
    found: Dict[str, SourceItem] = {}
    newest = cursor
    for number in range(MAX_PAGES):
        rows = _page(url, agent, number)
        fresh = [r for r in rows if cursor is None or str(r.get("created_at") or "") > cursor]
        for row in fresh:
            newest = max(newest or "", str(row["created_at"]))
            item = _item(row, oldest)
            if item is not None:
                found.setdefault(item.item_id, item)
        # The first run needs no more than it takes.
        if len(fresh) < PAGE or (cursor is None and len(found) >= MAX_ITEMS):
            break
    items = sorted(found.values(), key=lambda i: str(i.cursor), reverse=cursor is None)
    logger.info("orkl: %d report(s) with a text since %s", len(items), cursor or "ever")
    return items, newest


TRANSPORT = Transport(
    name=NAME, list_items=list_items, min_host_interval_s=1.0, max_items=lambda _source: MAX_ITEMS
)
