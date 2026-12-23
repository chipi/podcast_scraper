"""0085's equivalence check: Public's port (``podcast_scraper.transcription.asr_loops``) against
Eval's reference outputs (eval-data 28d40492, ``projects/asr_loops``), on rhx_clone_rebuild4.

It writes ``scan2.jsonl``, ``loops15.jsonl`` and ``final_ids.json`` the way the reference's
``scan.py``, ``looprate15.py`` and ``final.py`` do (the same queries, fields and order), with every
loop measure from the port, then compares each file's bytes with the reference run's.

    python equiv.py REFERENCE_OUT_DIR PORT_OUT_DIR

``loops15.jsonl`` carries 12 words of transcript text (``head``), as the reference's does: keep
both directories out of git.
"""

import hashlib
import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

ITEMS = text("""
    SELECT ci.item_id, ci.natural_id, ci.source_id, ci.duration_s, ci.served, ci.language,
           d.document_id, a.body AS asr
    FROM corpus.content_items ci
    JOIN corpus.item_sidecars a ON a.item_id = ci.item_id AND a.kind = 'asr'
    JOIN corpus.documents d
      ON d.item_id = ci.item_id AND d.kind = 'transcript' AND d.variant = 'raw'
    WHERE ci.content_type = 'podcast_episode'
    ORDER BY ci.item_id""")
DOC_SEGS = text(
    "SELECT seq, text, start_ms, end_ms FROM corpus.segments WHERE document_id = :d ORDER BY seq"
)
ITEM_SEGS = text(
    """SELECT s.seq, s.text, s.start_ms, s.end_ms, s.speaker_label FROM corpus.segments s
    JOIN corpus.documents d ON d.document_id = s.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = 'raw' ORDER BY s.seq"""
)


def segs(rows):
    return [asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label) for r in rows]


def main(ref: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    engine = create_engine(ro38.url())
    scan_rows = []
    with engine.connect() as c:
        if c.execute(text("SELECT current_database()")).scalar_one() != ro38.DB:
            raise SystemExit("wrong database")
        c.execute(text("SET TRANSACTION READ ONLY"))
        with open(out / "scan2.jsonl", "w") as f:
            for r in c.execute(ITEMS).fetchall():
                ss = segs(c.execute(DOC_SEGS, {"d": r.document_id}).fetchall())
                dur_s = asr_loops.duration_of(r.duration_s, r.asr)
                s = asr_loops.signals(
                    " ".join(x.text or "" for x in ss), dur_s / 60 if dur_s else 0
                )
                a = r.asr or {}
                gap, prev = 0, 0
                for g in ss:
                    if g.start_ms is not None:
                        gap = max(gap, g.start_ms - prev)
                        prev = max(prev, g.end_ms or g.start_ms)
                tail = (dur_s * 1000 - prev) if dur_s else None
                row = {
                    "item_id": r.item_id,
                    "natural_id": r.natural_id,
                    "source_id": r.source_id,
                    "served": r.served,
                    "language": r.language,
                    "duration_s": dur_s,
                    "segments": len(ss),
                    **s,
                    "max_gap_s": round(gap / 1000, 1),
                    "tail_s": round(tail / 1000, 1) if tail is not None else None,
                    "model": a.get("model"),
                    "failed_over": a.get("failed_over"),
                    "speech_coverage": a.get("speech_coverage"),
                    "speech_audio_ratio": a.get("speech_audio_ratio"),
                    "punct_retried": (a.get("punctuation") or {}).get("retried"),
                    "untranscribed_speech": len(a.get("untranscribed_speech") or []),
                    "invented_lines_removed": a.get("invented_lines_removed"),
                    "speech_coverage_failover": a.get("speech_coverage_failover"),
                }
                scan_rows.append(row)
                f.write(json.dumps(row) + "\n")
        flagged = []
        with open(out / "loops15.jsonl", "w") as f:
            for sr in (x for x in scan_rows if x["loop_words"] >= asr_loops.MIN_LOOP_WORDS):
                ss = segs(c.execute(ITEM_SEGS, {"i": sr["item_id"]}).fetchall())
                loop, words = asr_loops.locate(ss, sr, sr["duration_s"] or 0)
                f.write(
                    json.dumps(
                        {
                            "item_id": sr["item_id"],
                            "source_id": sr["source_id"],
                            "served": sr["served"],
                            "model": sr["model"],
                            "lang": sr["language"],
                            "loop_words": loop.loop_words,
                            "secs": loop.secs,
                            "wps": loop.wps,
                            "at_frac": loop.at_frac,
                            "period": loop.period,
                            "period_match": loop.period_match,
                            "repeats": loop.repeats,
                            "past_end_s": loop.past_end_s,
                            "head": " ".join(words[loop.first_word : loop.first_word + 12]),
                        }
                    )
                    + "\n"
                )
                if loop.is_loop:
                    flagged.append(sr["item_id"])
        c.rollback()
    engine.dispose()
    json.dump(flagged, open(out / "final_ids.json", "w"))
    same = True
    for name in ("scan2.jsonl", "loops15.jsonl", "final_ids.json"):
        a, b = (ref / name).read_bytes(), (out / name).read_bytes()
        ok = a == b
        same &= ok
        print(f"{'SAME' if ok else 'DIFF'} {name} sha256 {hashlib.sha256(b).hexdigest()}")
    print(f"flagged {len(flagged)}")
    print("EQUIVALENT" if same else "NOT EQUIVALENT")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
