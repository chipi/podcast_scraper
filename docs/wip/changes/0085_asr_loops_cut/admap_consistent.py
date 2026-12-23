"""0085: is each listed item's ad map consistent with its current documents? Read-only; ids,
offsets and counts only, no text.

Per map: (a) ``source_length`` is the raw length; (b) each ``excised_texts`` entry is the raw
text at its range; (c) the raw body without the map's ranges is the ad-free body. A map passing
all three is right whatever ``admap_rebuild.py``'s alignment gives (an alignment can put a range
edge either side of a repeated character). On a map failing (c), where the two bodies first
differ, as offsets.

    python admap_consistent.py
"""

import json
from pathlib import Path

import ro38
from admap_rebuild import LIST, segs
from sqlalchemy import create_engine, text


def less(raw: str, ranges) -> str:
    kept, at = [], 0
    for a, b, *_r in ranges:
        kept.append(raw[at:a])
        at = b
    return "".join(kept) + raw[at:]


def main() -> None:
    items = [e["item_id"] for e in json.loads(Path(LIST).read_text())["items"]]
    data = {}
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in items:
            m = c.execute(
                text("SELECT body FROM corpus.podcast_ad_maps WHERE item_id = :i"), {"i": i}
            ).scalar_one_or_none()
            if m is not None:
                data[i] = (m, segs(c, i, "raw"), segs(c, i, "adfree"))
        c.rollback()
    engine.dispose()
    ok = 0
    for i, (m, raw_s, ad_s) in sorted(data.items()):
        raw, ad = "".join(raw_s or []), "".join(ad_s or [])
        ranges = m.get("excised_ranges") or []
        texts = m.get("excised_texts") or []
        a = m.get("source_length") == len(raw)
        b = len(texts) == len(ranges) and all(
            raw[x:y] == t for (x, y, *_r), t in zip(ranges, texts)
        )
        got = less(raw, ranges)
        cc = got == ad
        if a and b and cc:
            ok += 1
            continue
        where = next((k for k, (p, q) in enumerate(zip(got, ad)) if p != q), min(len(got), len(ad)))
        print(
            f"item {i}: source_length {'ok' if a else 'STALE'}; texts {'ok' if b else 'DIFFER'};"
            f" raw less ranges == ad-free {cc} (lengths {len(got)} vs {len(ad)},"
            f" first difference at {where})"
        )
    print(f"maps {len(data)}; consistent on all three {ok}")


if __name__ == "__main__":
    main()
