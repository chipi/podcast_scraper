"""273 on the clone: the stored map's ranges and 0085's rebuilt [0, 94), each against the served
ad-free body. Read-only; offsets and lengths only.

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
    m = c.execute(text("SELECT body FROM corpus.podcast_ad_maps WHERE item_id = 273")).scalar_one()
    raw, ad = "".join(segs(c, 273, "raw")), "".join(segs(c, 273, "adfree"))
    c.rollback()
engine.dispose()
for name, ranges in (
    ("stored", m["excised_ranges"]),
    ("rebuilt", REBUILT_MAPS[273]["excised_ranges"]),
):
    got = less(raw, ranges)
    print(
        f"{name}: ranges {[r[:2] for r in ranges]}; raw less ranges == ad-free {got == ad}"
        f" (lengths {len(got)} vs {len(ad)}); source_length {m['source_length']} raw {len(raw)}"
    )
