"""Per named item: its ad map against its documents, as offsets and lengths only (no text).
Read-only.

Raw and ad-free body lengths, the map's excised_ranges and source_length, every difference
between the raw body less the ranges and the ad-free body (character opcodes, with their
offsets in both and whether each side is whitespace only), and whether the raw body and each
excised range start on a speaker label (``asr_loops._LABEL``), with its length.

    python admap_items.py ITEM...
"""

import sys
from difflib import SequenceMatcher

import ro38
from admap_consistent import less
from admap_rebuild import segs
from sqlalchemy import create_engine, text

from podcast_scraper.transcription.asr_loops import _LABEL

items = [int(a) for a in sys.argv[1:]]
engine = create_engine(ro38.url())
data = {}
with engine.connect() as c:
    c.execute(text("SET TRANSACTION READ ONLY"))
    for i in items:
        m = c.execute(
            text("SELECT body FROM corpus.podcast_ad_maps WHERE item_id = :i"), {"i": i}
        ).scalar_one()
        data[i] = (m, segs(c, i, "raw"), segs(c, i, "adfree"))
    c.rollback()
engine.dispose()
for i in items:
    m, raw_s, ad_s = data[i]
    if raw_s is None or ad_s is None:
        print(f"item {i}: no raw or no ad-free document")
        continue
    raw, ad = "".join(raw_s), "".join(ad_s)
    ranges = [r[:2] for r in m.get("excised_ranges") or []]
    got = less(raw, ranges)
    label = _LABEL.match(raw)
    print(
        f"item {i}: raw {len(raw)} chars ({len(raw_s)} segments), ad-free {len(ad)} chars"
        f" ({len(ad_s)} segments), source_length {m.get('source_length')},"
        f" preroll_cut_end {m.get('preroll_cut_end')},"
        f" postroll_cut_start {m.get('postroll_cut_start')}"
    )
    print(f"  excised_ranges {ranges}; raw starts on a label: {label.end() if label else 'no'}")
    for a, b in ranges:
        lab = _LABEL.match(raw, a)
        print(
            f"  range [{a},{b}): {b - a} chars;"
            f" a label at its start: {lab.end() - a if lab else 'no'}"
        )
    for op, i1, i2, j1, j2 in SequenceMatcher(None, got, ad, autojunk=False).get_opcodes():
        if op != "equal":
            print(
                f"  {op}: raw-less[{i1},{i2}) {i2 - i1} chars, ad-free[{j1},{j2}) {j2 - j1} chars;"
                f" whitespace only {got[i1:i2].strip() == ''}/{ad[j1:j2].strip() == ''}"
            )
