"""0085: how much of each GI quote over a cut is loop text, on the exact placement. Read-only;
prints numbers, no text.

The quotes are ``predict_0085.py``'s ``evidence_over_cut``. For each, the item's first round
(``asr_loops.exact_stretch`` on the raw segments) gives the loop's characters, from its first
word's start to its last word's end; the quote's characters are its evidence row's span,
``(start_seq, start_offset)`` to ``(end_seq, end_offset)``, in the ad-free document, matched to
the raw segments by times and text. Later rounds are not measured here; the one quote they reach
(item 3407's) is inside round 1 already.

    python loop_share.py PREDICT.json
"""

import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

EV = text("""SELECT e.evidence_id, e.item_id, e.document_id, e.start_seq, e.start_offset,
    e.end_seq, e.end_offset, e.text FROM corpus.evidence e WHERE e.evidence_id = :e""")
SEGS = text("""SELECT s.seq, s.text, s.start_ms, s.end_ms, s.speaker_label FROM corpus.segments s
    JOIN corpus.documents d ON d.document_id = s.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = :v ORDER BY s.seq""")


def main(predict: Path) -> None:
    ids = json.loads(predict.read_text())["evidence_over_cut"]
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for eid in ids:
            e = c.execute(EV, {"e": eid}).one()
            raw = c.execute(SEGS, {"i": e.item_id, "v": "raw"}).fetchall()
            adf = c.execute(SEGS, {"i": e.item_id, "v": "adfree"}).fetchall()
            to_raw = {
                a.seq: r.seq
                for a in adf
                for r in raw
                if (a.start_ms, a.end_ms, a.text) == (r.start_ms, r.end_ms, r.text)
            }
            adf_text = {a.seq: a.text or "" for a in adf}
            segs = [
                asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label) for r in raw
            ]
            words, a, b = asr_loops.exact_stretch(segs)
            lo = (words[a].seq, words[a].start)
            hi = (words[b].seq, words[b].end)
            total = inside = 0
            quote = []
            for q in range(e.start_seq, e.end_seq + 1):
                body = adf_text.get(q, "")
                s = e.start_offset if q == e.start_seq else 0
                t = e.end_offset if q == e.end_seq else len(body)
                quote.append(body[s:t])
                total += t - s
                rq = to_raw.get(q)
                if rq is None:
                    continue
                la = lo[1] if rq == lo[0] else (0 if lo[0] < rq else len(body))
                lb = hi[1] if rq == hi[0] else (len(body) if rq < hi[0] else 0)
                inside += max(0, min(t, lb) - max(s, la))
            same = " ".join(quote).split() == (e.text or "").split()
            print(
                f"item {e.item_id} evidence {eid}: quote chars {total}, inside the loop {inside} "
                f"({inside / total:.0%}); span reproduces the stored quote text: {same}"
            )
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
