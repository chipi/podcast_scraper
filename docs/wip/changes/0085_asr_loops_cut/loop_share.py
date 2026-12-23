"""0085: how much of each GI quote over a loop is loop text. Read-only; prints numbers, no text.

The loop is placed with ``asr_loops`` on the raw document's segments (the items listed are the
aligned ones, whose ad-free segments over the loop are the raw ones). A quote's characters are
the span its evidence row names, ``(start_seq, start_offset)`` to ``(end_seq, end_offset)``; the
loop's characters run from its first word's start to its last word's end. Words are found the way
``asr_loops.norm_words`` finds them, with labels and timestamps blanked to keep positions.

    python loop_share.py LOOPS_DIR
"""

import json
import re
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

WORD = re.compile(r"[a-z0-9']+")
SEGS = text("""SELECT s.seq, s.text, s.start_ms, s.end_ms FROM corpus.segments s
    JOIN corpus.documents d ON d.document_id = s.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = 'raw' ORDER BY s.seq""")
EV = text("""SELECT e.evidence_id, e.document_id, e.start_seq, e.start_offset, e.end_seq,
    e.end_offset, e.text FROM corpus.evidence e
    JOIN corpus.documents d ON d.document_id = e.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = 'adfree'
      AND e.start_seq <= :s1 AND e.end_seq >= :s0 ORDER BY e.evidence_id""")
ADF = text(
    """SELECT s.seq, s.text FROM corpus.segments s WHERE s.document_id = :d ORDER BY s.seq"""
)


def word_spans(body: str):
    blank = asr_loops._LABEL.sub(lambda m: " " * len(m.group(0)), body)
    blank = asr_loops._TS.sub(lambda m: " " * len(m.group(0)), blank)
    low = blank.lower()
    if len(low) != len(body):
        raise SystemExit("lowercasing changed a segment's length")
    spans = [(m.start(), m.end()) for m in WORD.finditer(low)]
    if [low[a:b] for a, b in spans] != asr_loops.norm_words(body):
        raise SystemExit("word positions do not reproduce norm_words")
    return spans


def main(out: Path) -> None:
    gi = [json.loads(x) for x in (out / "gi_overlap.jsonl").read_text().splitlines()]
    scan = {
        r["item_id"]: r for r in map(json.loads, (out / "scan2.jsonl").read_text().splitlines())
    }
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for g in (g for g in gi if g["quotes"]):
            rows = c.execute(SEGS, {"i": g["item_id"]}).fetchall()
            segs = [asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms) for r in rows]
            r = scan[g["item_id"]]
            loop, _ = asr_loops.locate(segs, r, r["duration_s"] or 0)
            pos = []
            for s in segs:
                pos += [(s.seq, a, b) for a, b in word_spans(s.text or "")]
            lo, hi = (pos[loop.first_word][0], pos[loop.first_word][1]), pos[loop.last_word][::2]
            for e in c.execute(
                EV, {"i": g["item_id"], "s0": g["raw_seq"][0], "s1": g["raw_seq"][1]}
            ):
                adf = {s.seq: s.text or "" for s in c.execute(ADF, {"d": e.document_id})}
                total = inside = 0
                quote = []
                for q in range(e.start_seq, e.end_seq + 1):
                    body = adf.get(q, "")
                    a = e.start_offset if q == e.start_seq else 0
                    b = e.end_offset if q == e.end_seq else len(body)
                    quote.append(body[a:b])
                    total += b - a
                    la = lo[1] if q == lo[0] else (0 if lo[0] < q else len(body))
                    lb = hi[1] if q == hi[0] else (len(body) if q < hi[0] else 0)
                    inside += max(0, min(b, lb) - max(a, la))
                matches = " ".join(quote).split() == (e.text or "").split()
                print(
                    f"item {g['item_id']} evidence {e.evidence_id}: quote chars {total}, "
                    f"inside the loop {inside} ({inside / total:.0%}); "
                    f"span reproduces the stored quote text: {matches}"
                )
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
