"""0085, eval's C11 rule 2: every stretch of every round on the 134 (the migration's cut at its
cap) whose unit is periodic and which ends on a partial final repetition with speech after it.
Read-only; ids, seqs and counts only, no text.

A round's stretch S is its words as they stood that round, p the rule's period. It is in the
class when p > 0, n = len(S) is not a multiple of p, S's last n mod p words are the unit's first
n mod p words (S[:n mod p]), and a word follows S. The words at stake are those n mod p: the
general rule would keep them.

    python partial_tail.py LOOPS_DIR
"""

import json
import sys
from pathlib import Path

import ro38
from rounds import SEGS
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops


def main(loops_dir: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    scan = {
        r["item_id"]: r
        for r in map(json.loads, (loops_dir / "scan2.jsonl").read_text().splitlines())
    }
    engine = create_engine(ro38.url())
    fetched = {}
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in ids:
            fetched[i] = c.execute(SEGS, {"i": i}).fetchall()
        c.rollback()
    engine.dispose()
    stretches = periodic = 0
    hits = []
    for i in ids:
        current = [
            asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label)
            for r in fetched[i]
        ]
        res = asr_loops.cut_until_clear(current, scan[i]["duration_s"] or 0)
        for k, rnd in enumerate(res.rounds, 1):
            words = asr_loops.segment_words(current)
            s = [w.word for w in words[rnd.first : rnd.last + 1]]
            p, n = rnd.loop.period, len(s)
            stretches += 1
            if p > 0:
                periodic += 1
                tail = n % p
                if tail and s[-tail:] == s[:tail] and rnd.last + 1 < len(words):
                    hits.append((i, k, words[rnd.last].seq, p, n, tail, words[rnd.last + 1].seq))
            current = asr_loops.apply_plan(current, rnd.plan)
    print(
        f"stretches {stretches}; with a period {periodic};"
        f" ending on a partial repetition {len(hits)}"
    )
    for i, k, seq, p, n, tail, nxt in hits:
        print(
            f"  item {i} round {k}: last word in seq {seq}, period {p}, stretch {n} words,"
            f" {tail} words of a truncated unit, next word in seq {nxt}"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
