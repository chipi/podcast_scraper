"""Which document's seq does a verdict row's segment_idx count? Hash each variant's segments within
10 seqs of the row's ``segment_idx`` and compare with its ``line_sha256``. Prints matches only, no
text. Read-only.

    python verdict_coord.py VERDICT.tsv NATURAL_ID SEGMENT_IDX   # one row
    python verdict_coord.py VERDICT.tsv --first N                # the first N rows with an index
"""

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.upgrade.reviewer_verdicts import line_sha256

NEAR = text(
    "SELECT d.variant, s.seq, s.text FROM corpus.content_items i"
    " JOIN corpus.documents d ON d.item_id = i.item_id AND d.kind = 'transcript'"
    " JOIN corpus.segments s ON s.document_id = d.document_id AND s.item_id = d.item_id"
    " WHERE i.natural_id = :n AND i.served = 1 AND s.seq BETWEEN :a AND :b"
)


def _rows(tsv: Path) -> List[Dict[str, Any]]:
    lines = [ln for ln in tsv.read_text().splitlines() if not ln.startswith("#")]
    rows = csv.DictReader(lines, delimiter="\t")
    return [r for r in rows if (r.get("segment_idx") or "").strip()]


def _matches(c: Any, natural: str, idx: int, want: str) -> List[Tuple[str, int]]:
    near = c.execute(NEAR, {"n": natural, "a": idx - 10, "b": idx + 10}).all()
    return [(v, int(seq)) for v, seq, body in near if line_sha256(body or "") == want]


def main(argv: List[str]) -> None:
    tsv = Path(argv[1])
    rows = _rows(tsv)
    if argv[2] == "--first":
        picked = rows[: int(argv[3])]
    else:
        picked = [
            r for r in rows if r["episode_id"] == argv[2] and r["segment_idx"].strip() == argv[3]
        ]
    engine = create_engine(ro38.url())
    hits = 0
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for k, r in enumerate(picked):
            idx = int(r["segment_idx"])
            found = _matches(c, r["episode_id"], idx, r["line_sha256"].strip())
            hits += bool(found)
            print(f"row {k} segment_idx {idx}:", found or "no match")
        c.rollback()
    engine.dispose()
    print(f"{hits} of {len(picked)} rows match a segment")


if __name__ == "__main__":
    main(sys.argv)
