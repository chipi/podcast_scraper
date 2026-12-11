#!/usr/bin/env python3
"""Batch 3 item 8's acceptance table: for every show, what its feed declares, what the corpus
stores, what the Player shows, and a verdict (the operator, 2026-12-10: "every show checked, a
per-show table ... on rehearsal before merge and on prod after the migration").

    licence_acceptance_table.py <postgres url> [<feeds dir with manifest.tsv>] > table.md

Read only: one READ ONLY transaction, SELECTs only.

- Declared: the channel record this code's ``channel_licence`` reads from each fetched feed
  (``manifest.tsv``: url, file name, tab-separated). Without a feeds dir the column says so.
- Stored: ``corpus.sources.licence``, compared with the newest served episode's
  ``source_attrs`` licence, which is what the rows catalog serves (``catalog_rows.catalog_row``).
- Shown: the show page's line is ``summary_label`` of that record, as ``GET /podcasts`` calls it;
  the episode sheet's is chosen per served episode as the Player's ``_episode_licence_line`` does.
- Publisher shown: where a line naming no holder gains the feed's ``itunes:author``
  (``publisher_name`` of ``sources.type_attrs.feed_authors``): the show page, and how many
  episode sheets.
- Verdict: the worse of the show page's and every episode sheet line's (``verdict``).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

import psycopg

from podcast_scraper.rss import licence as lic
from podcast_scraper.rss.parser import safe_fromstring

_IDENT = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\d{5,}", re.I)
_NOTICE = re.compile(r"©|\(c\)|copyright|all rights reserved", re.I)
_RANK = {"wrong": 0, "unclear": 1, "nothing declared": 2, "right": 3}

Decls = tuple[tuple[str, str, Optional[str]], ...]


def _decls(record: Any) -> Decls:
    """What a record declares, as written (before ``effective_record`` reads it)."""
    if record is None:
        return ()
    if isinstance(record, str):
        record = lic.LicenceRecord.model_validate_json(record)
    elif isinstance(record, dict):
        record = lic.LicenceRecord.model_validate(record)
    return tuple((d.mechanism, d.raw.strip(), d.url) for d in record.declarations)


def _show(ds: Decls) -> str:
    if not ds:
        return "(none)"
    return "; ".join(f"{m}: {r!r}" + (f" <{u}>" if u else "") for m, r, u in ds)


def verdict(line: Optional[str], record: Any) -> str:
    """right: a recognised licence, or the copyright text as written and called copyright, with no
    platform identifier and not cut. nothing declared: "No licence declared" while what is left of
    the record holds nothing to show. unclear: a notice naming no holder (a year, "All rights
    reserved"); the feed cannot say more. wrong: anything else."""
    eff = lic.effective_record(record)
    if line is None:
        return "wrong (no line)"
    if line == lic.NO_LICENCE_LABEL:
        empty = eff is None or all(
            not lic._without_identifiers(d.raw) or (d.mechanism == "podcast_license" and not d.url)
            for d in eff.declarations
        )
        return "nothing declared" if empty else "wrong (a declaration dropped)"
    if _IDENT.search(line):
        return "wrong (identifier shown)"
    shown = lic.split_publisher(line)[0] or ""
    if shown.endswith("…"):
        return "wrong (cut)"
    if eff is not None and any(d.known for d in eff.declarations):
        return "right (licence)"
    if lic.names_no_holder(shown):
        return "unclear (no holder)"
    if shown.startswith(lic._COPYRIGHT_PREFIX) or _NOTICE.search(shown):
        return "right (copyright)"
    return "wrong (not called copyright)"


def _worst(verdicts: list[str]) -> str:
    return min(verdicts, key=lambda v: _RANK[v.split(" (")[0]])


def _feeds(feeds_dir: Optional[Path]) -> dict[str, lic.LicenceRecord]:
    out: dict[str, lic.LicenceRecord] = {}
    if feeds_dir is None:
        return out
    for row in (feeds_dir / "manifest.tsv").read_text().splitlines():
        url, fname, *_ = row.split("\t")
        path = feeds_dir / fname
        if not path.exists():
            continue
        try:
            root = safe_fromstring(path.read_bytes())
        except Exception:  # noqa: BLE001 - a feed that does not parse counts as not fetched
            continue
        channel = next(
            (e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("channel")), None
        )
        if channel is not None:
            out[url] = lic.channel_licence(channel, url, url, "acceptance")
    return out


def main(argv: list[str]) -> int:
    db_url = argv[1]
    feeds_dir = Path(argv[2]) if len(argv) > 2 else None
    feeds = _feeds(feeds_dir)
    rows: list[str] = []
    tally: dict[str, int] = {}
    with psycopg.connect(db_url) as conn:
        conn.read_only = True
        sources = conn.execute(
            "SELECT source_id, title, licence, type_attrs->'feed_authors' FROM corpus.sources "
            "WHERE content_type = 'podcast_episode' ORDER BY title"
        ).fetchall()
        for source_id, title, stored_text, authors in sources:
            stored = json.loads(stored_text) if stored_text else None
            episodes = conn.execute(
                "SELECT source_attrs->>'licence', type_attrs->'licence' FROM corpus.content_items "
                "WHERE source_id = %s AND content_type = 'podcast_episode' AND served = 1 "
                "ORDER BY published_at DESC NULLS LAST",
                (source_id,),
            ).fetchall()
            newest = episodes[0][0] if episodes else None
            publisher = lic.publisher_name(authors)
            show_line = lic.summary_label(newest, publisher=publisher)
            verdicts = [verdict(show_line, newest)]
            sheet: dict[Optional[str], int] = {}
            own_scope = 0
            for show_record, own_record in episodes:
                own = lic.effective_record(own_record)
                if own is not None and own.status == "declared":
                    own_scope += 1
                    line, basis = lic.summary_label(own, publisher=publisher), own_record
                else:
                    line, basis = (
                        lic.summary_label(show_record, publisher=publisher) if show_record else None
                    ), show_record
                if line not in sheet:
                    verdicts.append(verdict(line, basis))
                sheet[line] = sheet.get(line, 0) + 1
            v = _worst(verdicts)
            tally[v.split(" (")[0]] = tally.get(v.split(" (")[0], 0) + 1
            declared = feeds.get((stored or {}).get("source_feed_url", ""))
            if feeds_dir is None:
                feed_eq = "no feeds dir"
            elif declared is None:
                feed_eq = "not fetched"
            else:
                feed_eq = "yes" if _decls(declared) == _decls(stored) else "NO"
            row_eq = "yes" if _decls(stored) == _decls(newest) else "NO"
            lines = "; ".join(f"{k!r} ×{n}" for k, n in sheet.items()) if len(sheet) > 1 else "same"
            sheets_with = sum(n for k, n in sheet.items() if lic.split_publisher(k)[1])
            where = (["show page"] if lic.split_publisher(show_line)[1] else []) + (
                [f"{sheets_with} of {len(episodes)} episode sheets"] if sheets_with else []
            )
            gained = f"{publisher} ({', '.join(where)})" if where else "-"
            rows.append(
                f"| {len(rows) + 1} | {title.replace('|', '/')} "
                f"| {_show(_decls(declared)) if declared else '-'} | {_show(_decls(stored))} "
                f"| {feed_eq} / {row_eq} | {show_line} | {lines} "
                f"| {own_scope} of {len(episodes)} | {gained} | {v} |"
            )
    print(
        "| # | Show | Feed declares | Stored (`sources.licence`) | Feed = stored / source = "
        "episode rows | Shown: show page | Episode sheet, when not the show's line | Episodes "
        "on their own record | Publisher shown | Verdict |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    print("\n".join(rows))
    print()
    print(
        "TALLY " + ", ".join(f"{k} {n}" for k, n in sorted(tally.items())) + f"; shows {len(rows)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
