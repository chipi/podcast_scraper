"""0085: how many of the 134 items have an ad map, and on each whether ``chars_removed`` equals the
sum of its ``excised_ranges`` lengths and ``source_length`` the raw body's length. Read-only;
counts and item ids only.

    python admap_fields.py LOOPS_DIR
"""

import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

MAPS = text("""SELECT m.item_id, m.body,
        (SELECT sum(length(s.text)) FROM corpus.documents d JOIN corpus.segments s
            ON s.document_id = d.document_id AND s.item_id = d.item_id
          WHERE d.item_id = m.item_id AND d.kind = 'transcript' AND d.variant = 'raw'
            AND NOT EXISTS (SELECT 1 FROM corpus.documents x
                WHERE x.supersedes_id = d.document_id)) AS raw_len
    FROM corpus.podcast_ad_maps m WHERE m.item_id = ANY(:i) ORDER BY m.item_id""")


def main(loops_dir: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        rows = c.execute(MAPS, {"i": ids}).all()
        c.rollback()
    engine.dispose()
    summed, length = [], []
    for item, body, raw_len in rows:
        total = sum(b - a for a, b in body.get("excised_ranges") or [])
        if body.get("chars_removed") != total:
            summed.append((item, body.get("chars_removed"), total))
        if body.get("source_length") != raw_len:
            length.append(item)
    print(f"items with an ad map: {len(rows)} of {len(ids)}")
    print(f"chars_removed != sum of ranges: {len(summed)}", summed)
    print(f"source_length != raw length: {len(length)}", length)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
