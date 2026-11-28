"""The Guardian Content API transport: the newest articles with their text (E05).

The API gives each article's body, byline and language, so its items arrive with their text and
no page is fetched; the JSON record is kept as the raw cache (``.raw.json``). The key is read from
the variable the source's ``api_key_env`` names, else ``GUARDIAN_API_KEY``, and never written to a
log (the shared downloader redacts ``api-key`` in every URL it logs). Without a key the source
lists nothing, and says so (naming the source, not the variable). An article's cursor value is
its ``webPublicationDate``; the run moves the cursor only past articles that wrote
(``workflow.text_in``), and caps what it writes at the source's ``max_items``. The news re-check
reads one article again by its id (:func:`reread`, CRFC-006 B.2 step 1).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode, urlsplit

from ..content_types import SourceItem, Transport
from ..rss import downloader
from . import extract, listing
from .fetch import complete, source_spec, TIMEOUT_S, user_agent

logger = logging.getLogger(__name__)

NAME = "guardian"
KEY_ENV = "GUARDIAN_API_KEY"
FIELDS = "body,byline,trailText,lang"


# After a cursor the API is read oldest first from the cursor's day (``from-date`` takes a day, not
# a time), so the articles of that day up to the cursor come first and are skipped here: it pages
# to the last page, at most this many pages a run. It does not stop at the cap: the run caps, and
# counts only the articles not yet written (``workflow.text_in``), so an article that holds the
# cursor does not keep the newer ones off the listing.
PAGE_SIZE_AFTER_CURSOR = 50
MAX_PAGES = 5


def _request_url(
    source: Any, page_size: int, cursor: Optional[str], key: str, page: int = 1
) -> str:
    base = str(getattr(source, "url", "") or "")
    params: Dict[str, Any] = {
        "order-by": "oldest" if cursor else "newest",
        "page-size": page_size,
        "show-fields": FIELDS,
        "api-key": key,
    }
    if cursor:
        params["from-date"] = cursor[:10]
    if page > 1:
        params["page"] = page
    joiner = "&" if urlsplit(base).query else "?"
    return base + joiner + urlencode(params)


def _key(source: Any) -> str:
    return os.environ.get(source_spec(source).api_key_env or KEY_ENV, "").strip()


def body_text(result: Dict[str, Any]) -> str:
    """An API record's article text, as its item's text is made."""
    fields = result.get("fields") or {}
    return extract.strip_boilerplate(extract._blocks_text(str(fields.get("body") or "")))


def item_url(source: Any, item_id: str, key: str) -> str:
    """One article's API record: the source's API host and the article's id as the path."""
    parts = urlsplit(str(getattr(source, "url", "") or ""))
    query = urlencode({"show-fields": FIELDS, "api-key": key})
    return f"{parts.scheme}://{parts.netloc}/{item_id.lstrip('/')}?{query}"


def reread(source: Any, item_id: str) -> Tuple[int, Optional[Dict[str, Any]]]:
    """One article's API record read again (the news re-check): ``(http_status, record)``, the
    record ``None`` unless the API answered 2xx with one. ``http_status`` is 0 when nothing came
    back, or no key is set."""
    key = _key(source)
    if not key:
        logger.warning(
            "news guardian: %s: the API key variable is not set; nothing re-read",
            getattr(source, "url", ""),
        )
        return 0, None
    resp = downloader.http_get_response(
        item_url(source, item_id, key), user_agent(source), TIMEOUT_S
    )
    if resp is None:
        return 0, None
    if not 200 <= resp.status_code < 300:
        return resp.status_code, None
    try:
        content = (resp.json().get("response") or {}).get("content")
    except ValueError:
        return resp.status_code, None
    return resp.status_code, content if isinstance(content, dict) else None


def item_from_record(result: Dict[str, Any], source: Any) -> Optional[SourceItem]:
    """An API record as a written-ready item (the re-check's next version), or ``None``."""
    return _item(result, source)


def _item(result: Dict[str, Any], source: Any) -> Optional[SourceItem]:
    """One API result as a written-ready item, or ``None`` (no text, or a language we do not
    ingest)."""
    fields = result.get("fields") or {}
    text = body_text(result)
    if not text:
        return None
    listed = SourceItem(
        item_id=str(result.get("id") or ""),
        url=str(result.get("webUrl") or ""),
        metadata={
            "title": result.get("webTitle"),
            "published_at": result.get("webPublicationDate"),
            "transport_ids": {NAME: result.get("id")},
        },
    )
    return complete(
        listed,
        source,
        text,
        method=NAME,
        declared_language=fields.get("lang"),
        byline_raw=fields.get("byline") or None,
        raw=json.dumps(result, ensure_ascii=False, indent=2),
        raw_suffix=".json",
    )


def list_items(source: Any, cursor: Optional[str]) -> Tuple[List[SourceItem], Optional[str]]:
    """The articles published after ``cursor`` (oldest first; the newest without a cursor). A
    first page that cannot be read raises, as a podcast feed's does; a later one ends the listing
    there, reported as incomplete."""
    key = _key(source)
    if not key:
        # The variable is not named here: the config and docs/guides/NEWS_API_KEYS.md name it.
        logger.warning(
            "news guardian: %s: the API key variable is not set; the source lists nothing",
            getattr(source, "url", ""),
        )
        return [], cursor
    spec = source_spec(source)
    include = re.compile(spec.include_url_pattern) if spec.include_url_pattern else None
    exclude = re.compile(spec.exclude_url_pattern) if spec.exclude_url_pattern else None
    page_size = max(spec.max_items, PAGE_SIZE_AFTER_CURSOR) if cursor else spec.max_items
    items: List[SourceItem] = []
    newest = cursor
    read_all = False
    for page in range(1, (MAX_PAGES if cursor else 1) + 1):
        resp = downloader.fetch_url(
            _request_url(source, page_size, cursor, key, page), user_agent(source), TIMEOUT_S
        )
        try:
            body = (resp.json().get("response") or {}) if resp is not None else None
        except ValueError as exc:
            if page == 1:
                raise ValueError(
                    "Failed to parse RSS XML: news guardian: the API did not answer JSON"
                ) from exc
            body = None
        if body is None:
            if page == 1:
                # As a podcast feed's (stages/scraping.py): a soft feed incident, the cursor
                # kept. The URL is not named: it carries the key (the downloader's log redacts it).
                raise ValueError(
                    "Failed to fetch RSS feed. (news guardian: the API could not be reached)"
                )
            logger.warning("news guardian: page %d could not be read; listing ends there", page)
            break
        for result in body.get("results") or []:
            published = str(result.get("webPublicationDate") or "")
            link = str(result.get("webUrl") or "")
            if cursor and published and published <= cursor:
                continue
            if (include and not include.search(link)) or (exclude and exclude.search(link)):
                continue
            item = _item(result, source)
            if item is not None:
                items.append(dataclasses.replace(item, cursor=published or None))
            if published and (newest is None or published > newest):
                newest = published
        read_all = page >= int(body.get("pages") or 1)
        if read_all:
            break
    # The API lists everything from the cursor's day, so nothing falls out of a window here; a
    # listing that stopped before the last page reports its backlog as a lower bound.
    listing.listed(NAME, source, oldest_listed=None, complete=read_all)
    return items, newest


def _report(
    source: Any, before: Optional[str], after: Optional[str], waiting: int, taken: int
) -> None:
    listing.report_run(NAME, source, before, after, waiting, taken)


TRANSPORT = Transport(
    name=NAME,
    list_items=list_items,
    max_items=lambda source: source_spec(source).max_items,
    report_listing=_report,
)
