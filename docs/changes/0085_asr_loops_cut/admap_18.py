"""0085: the listed maps whose raw body less their ranges is not the served ad-free body, and why.
Read-only; ids, offsets, lengths and character classes only, no text.

Per such item: every migration receipt on its served ad-free document (documents, segments) and on
its ad map; then each place the two bodies differ (raw less the map's ranges against the
ad-free body), aligned by segment and then by character, as ``op raw[a, b) ad[x, y)`` with the
lengths and whether the characters on either side are all whitespace.

    python admap_18.py
"""

import json
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, List

import ro38
from admap_consistent import less
from admap_rebuild import DOC, LIST, segs
from sqlalchemy import create_engine, text

RECEIPTS = text("""SELECT m.natural_id, r.target_table, count(*) FROM corpus.migration_receipts r
    JOIN corpus.corpus_migrations m ON m.migration_id = r.migration_id
    WHERE (r.target_table IN ('documents', 'segments')
           AND (coalesce(r.before, r.after)->>'document_id')::bigint = :d)
       OR (r.target_table = 'podcast_ad_maps'
           AND (coalesce(r.before, r.after)->>'item_id')::bigint = :i)
    GROUP BY 1, 2 ORDER BY 1, 2""")


def diffs(a: str, b: str) -> List[str]:
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        ws = (a[i1:i2].strip() == "", b[j1:j2].strip() == "")
        out.append(
            f"{op} raw-less[{i1},{i2}) ({i2 - i1}) ad[{j1},{j2}) ({j2 - j1})"
            f" whitespace-only {ws[0]}/{ws[1]}"
        )
    return out


def main() -> None:
    items = [e["item_id"] for e in json.loads(Path(LIST).read_text())["items"]]
    rows: dict = {}
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in items:
            m: Any = c.execute(
                text("SELECT body FROM corpus.podcast_ad_maps WHERE item_id = :i"), {"i": i}
            ).scalar_one_or_none()
            if m is None:
                continue
            raw, ad = segs(c, i, "raw"), segs(c, i, "adfree")
            if raw is None or ad is None:
                continue
            got = less("".join(raw), m.get("excised_ranges") or [])
            if got == "".join(ad):
                continue
            d = c.execute(DOC, {"i": i, "v": "adfree"}).scalar_one()
            rec = list(c.execute(RECEIPTS, {"d": d, "i": i}))
            rows[i] = (got, "".join(ad), rec)
        c.rollback()
    engine.dispose()
    for i, (got, ad, rec) in sorted(rows.items()):
        print(f"item {i}: receipts {[(r[0], r[1], r[2]) for r in rec] or 'none'}")
        for line in diffs(got, ad)[:8]:
            print(f"  {line}")
    print(f"items {len(rows)}")


if __name__ == "__main__":
    main()
