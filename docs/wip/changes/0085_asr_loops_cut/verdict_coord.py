"""Which document's seq does a verdict row's segment_idx count? Hash each variant's segment at that
seq and compare with the row's line_sha256. Prints matches only, no text. Read-only.

    python verdict_coord.py VERDICT.tsv NATURAL_ID SEGMENT_IDX
"""

import csv
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.upgrade.reviewer_verdicts import line_sha256


def main(tsv: Path, natural: str, idx: int) -> None:
    lines = [ln for ln in tsv.read_text().splitlines() if not ln.startswith("#")]
    want = {
        r["line_sha256"].strip()
        for r in csv.DictReader(lines, delimiter="\t")
        if r["episode_id"] == natural and (r.get("segment_idx") or "").strip() == str(idx)
    }
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        rows = c.execute(
            text(
                "SELECT d.variant, s.seq, s.text FROM corpus.content_items i"
                " JOIN corpus.documents d ON d.item_id = i.item_id AND d.kind = 'transcript'"
                " JOIN corpus.segments s ON s.document_id = d.document_id AND s.item_id = d.item_id"
                " WHERE i.natural_id = :n AND i.served = 1 AND s.seq BETWEEN :a AND :b"
            ),
            {"n": natural, "a": idx - 10, "b": idx + 10},
        ).all()
        for variant, seq, body in rows:
            if line_sha256(body or "") in want:
                print("match", variant, "seq", seq)
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
