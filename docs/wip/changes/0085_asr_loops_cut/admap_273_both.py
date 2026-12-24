"""Bar 5's two maps on the clone (273 and 2974; eval, 2026-12-24): for each, the stored map's ranges
and 0085's rebuilt ranges, each as [start, end), and whether the raw body less them equals the
served ad-free body. Read-only; offsets and lengths only.

    python admap_273_both.py
"""

import ro38
from admap_consistent import less
from admap_rebuild import segs
from sqlalchemy import create_engine, text

from podcast_scraper.upgrade.migrations.m0085_asr_loops_cut import REBUILT_MAPS

engine = create_engine(ro38.url())
with engine.connect() as c:
    c.execute(text("SET TRANSACTION READ ONLY"))
    read = {}
    for item in sorted(REBUILT_MAPS):
        m = c.execute(
            text("SELECT body FROM corpus.podcast_ad_maps WHERE item_id = :i"), {"i": item}
        ).scalar_one()
        raw_s, ad_s = segs(c, item, "raw"), segs(c, item, "adfree")
        if raw_s is None or ad_s is None:
            raise SystemExit(f"item {item}: no raw or no ad-free document")
        read[item] = (m, "".join(raw_s), "".join(ad_s))
    c.rollback()
engine.dispose()
for item, (m, raw, ad) in read.items():
    for name, ranges in (
        ("stored", m["excised_ranges"]),
        ("rebuilt", REBUILT_MAPS[item]["excised_ranges"]),
    ):
        got = less(raw, ranges)
        print(
            f"{item} {name}: [start, end) {[list(r[:2]) for r in ranges]}; raw less them =="
            f" ad-free {got == ad} (lengths {len(got)} vs {len(ad)}); source_length"
            f" {m['source_length']} raw {len(raw)}"
        )
