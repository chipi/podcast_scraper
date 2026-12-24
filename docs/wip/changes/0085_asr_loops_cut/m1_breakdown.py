"""Eval's M1 breakdown: each transcript vector 0085's apply leaves stale or orphaned, measured in
a rolled-back transaction on rhx_clone_rebuild4 (as post_apply_checks.py).

The index cuts its own chunks from the item's analysis body (300 and 50 tokens), keyed by
position, not at search_chunks' bounds. For each item the cut region is the before body's span
from the first changed character to the last (the common prefix and suffix of the bodies before
and after). Each vector's chunk, before the apply, is classed against it: before it, overlapping
it, or after it. For a stale vector, also: whether its new text equals some before-chunk's text
of the item (the same text, at another index). Ids and counts only; no text is printed.

    env PYTHONPATH=<public wt>/src:<this dir> TMPDIR=<scratch> \
        python m1_breakdown.py PUBLIC_WT COMMON_WT
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import gate85
from sqlalchemy import text


def analysis_body(conn, item_id, language):
    from podcast_scraper.search.rows_source import _body_and_times, _chunked_documents

    analysis, _source, _lang = _chunked_documents(conn, item_id, language)
    return "" if analysis is None else _body_and_times(conn, item_id, analysis)[0]


def transcript_docs(conn, items, settings):
    from podcast_scraper.db.embeddings import text_hash
    from podcast_scraper.search.rows_source import item_docs_from_rows

    out = {}
    for item_id, _natural in items:
        for doc_id, body, meta in item_docs_from_rows(conn, item_id, **settings):
            if meta.get("doc_type") == "transcript":
                out[doc_id] = (
                    item_id,
                    text_hash(body),
                    meta.get("char_start"),
                    meta.get("char_end"),
                )
    return out


def region(before, after):
    p = 0
    n = min(len(before), len(after))
    while p < n and before[p] == after[p]:
        p += 1
    s = 0
    while s < n - p and before[-1 - s] == after[-1 - s]:
        s += 1
    return p, len(before) - s


def main(public: Path, common: Path) -> int:
    sys.path.insert(0, str(public / "docs/wip/changes/0081_bridge_ids_on_their_rows"))
    from shim import load

    load(str(common))
    from sqlalchemy import create_engine

    from podcast_scraper.config import Config
    from podcast_scraper.db.settings import normalize_url
    from podcast_scraper.search.two_tier_rows import config_build_settings
    from podcast_scraper.upgrade import rows
    from podcast_scraper.upgrade.migrations import m0085_asr_loops_cut as m
    from podcast_scraper.upgrade.registry import get_migrations

    if not any(x.id == m.MIGRATION_ID for x in get_migrations()):
        print("STOP: 0085 is not registered in this worktree")
        return 2
    build = config_build_settings(Config())
    settings = {k: build[k] for k in ("target_tokens", "overlap_tokens")}
    model = build["model_id"]
    listed = json.loads(m.AsrLoopsCutMigration().list_file.read_text())["items"]
    engine = create_engine(normalize_url(gate85.migrator_url()), pool_size=1, max_overflow=0)
    try:
        with engine.connect() as conn:
            print(
                "database:",
                conn.execute(text("SELECT current_database()")).scalar(),
                "model:",
                model,
            )
            items = conn.execute(
                text(
                    "SELECT item_id, natural_id, language FROM corpus.content_items"
                    " WHERE item_id = ANY(:i) ORDER BY item_id"
                ),
                {"i": [int(e["item_id"]) for e in listed]},
            ).all()
            cut_items = {i for i, _n, _l in items}
            bodies_before = {i: analysis_body(conn, i, lang) for i, _n, lang in items}
            before = transcript_docs(conn, [(i, n) for i, n, _l in items], settings)
            rows.apply_dry_run(conn, m.AsrLoopsCutMigration(), {})
            print("apply: verify passed")
            bodies_after = {i: analysis_body(conn, i, lang) for i, _n, lang in items}
            after = transcript_docs(conn, [(i, n) for i, n, _l in items], settings)
            ids = sorted(set(before) | set(after))
            stored: dict = dict(
                conn.execute(
                    text(
                        "SELECT object_id, text_hash FROM corpus.embeddings"
                        " WHERE kind = 'transcript' AND model = :m AND object_id = ANY(:o)"
                    ),
                    {"m": model, "o": ids},
                ).all()
            )
            conn.rollback()
            print("rolled back")
    finally:
        engine.dispose()

    regions = {i: region(bodies_before[i], bodies_after[i]) for i in cut_items}
    hashes_before = defaultdict(set)
    for _doc, (item, h, _a, _b) in before.items():
        hashes_before[item].add(h)
    classes: Counter = Counter()
    per_item: defaultdict = defaultdict(Counter)
    listing = defaultdict(list)
    outside = 0
    for doc, (item, h, a, b) in before.items():
        if doc not in stored or stored[doc] != h:
            continue
        if doc in after and after[doc][1] == h:
            continue
        kind = "orphaned" if doc not in after else "stale"
        if item not in cut_items:
            outside += 1
        r0, r1 = regions[item]
        where = (
            "before the cut region"
            if b <= r0
            else "after the cut region" if a >= r1 else "overlapping it"
        )
        how = ""
        if kind == "stale":
            how = (
                "; new text is another before-chunk's"
                if after[doc][1] in hashes_before[item]
                else "; new text is new"
            )
        classes[(kind, where + how)] += 1
        per_item[item][kind] += 1
        listing[(kind, where)].append(doc.rsplit(":", 1)[-1] if ":" in doc else doc)
    for k, n in sorted(classes.items()):
        print(k, n)
    print("outside the 134:", outside)
    print("items with any:", len(per_item))
    for item in sorted(per_item):
        r0, r1 = regions[item]
        print(
            f"  item {item}: {dict(per_item[item])}; cut region [{r0}, {r1})"
            f" of {len(bodies_before[item])}"
        )
    unchanged = sum(1 for i in cut_items if bodies_before[i] == bodies_after[i])
    print("items whose analysis body did not change:", unchanged)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
