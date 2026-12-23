"""0085: what the reference's placement and the exact one would each cut, on the 134. Read-only.

A word is loop text when it lies in a gram that already occurred within ``NEAR`` words, the
rule's own definition. Every word of the exact stretch is, by construction. For the reference's
placed range (``locate``'s first to last word), counted per item:

- ``speech_cut``: words in the range that are in no repeated gram (before the stretch, that is
  the passage's first unit or the speech before it; after it, the speech after the loop);
- ``loop_left``: words of the exact stretch outside the range (loop text the cut would leave).

Writes the per-item counts. With ``--show N``, prints N items' words around both ranges, the
reference's range in [ ] and the exact one in { }; that prints transcript text, so it goes to a
local terminal only, never into the repository.

    python placement_evidence.py LOOPS_DIR OUT.jsonl [--show N]
"""

import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

SEGS = text("""SELECT s.seq, s.text, s.start_ms, s.end_ms, s.speaker_label FROM corpus.segments s
    JOIN corpus.documents d ON d.document_id = s.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = 'raw' ORDER BY s.seq""")


def repeated_words(words):
    """Indices of words inside a gram seen within ``NEAR`` words before."""
    last, hit = {}, set()
    for i, g in enumerate(zip(*[words[k:] for k in range(asr_loops.GRAM)])):
        j = last.get(g)
        if j is not None and i - j <= asr_loops.NEAR:
            hit.update(range(i, i + asr_loops.GRAM))
        last[g] = i
    return hit


def main(loops_dir: Path, out_path: Path, show: int) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    scan = {
        r["item_id"]: r
        for r in map(json.loads, (loops_dir / "scan2.jsonl").read_text().splitlines())
    }
    engine = create_engine(ro38.url())
    results, shown = [], []
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in ids:
            rows = c.execute(SEGS, {"i": i}).fetchall()
            segs = [
                asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label)
                for r in rows
            ]
            ref, _ = asr_loops.locate(segs, scan[i], scan[i]["duration_s"] or 0)
            words, a, b = asr_loops.exact_stretch(segs)
            toks = [w.word for w in words]
            rep = repeated_words(toks)
            ra, rb = ref.first_word, ref.last_word
            in_ref = set(range(ra, rb + 1))
            in_exact = set(range(a, b + 1))
            r = {
                "item_id": i,
                "speech_cut": len(in_ref - rep),
                "loop_left": len(in_exact - in_ref),
                "exact_unrepeated": len(in_exact - rep),
                "ref": [ra, rb],
                "exact": [a, b],
            }
            results.append(r)
            shown.append((abs(ra - a) + abs(rb - b), i, toks, ra, rb, a, b))
        c.rollback()
    engine.dispose()
    out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    print(f"items {len(results)}")
    print(f"exact stretch words not loop text: {sum(r['exact_unrepeated'] for r in results)}")
    print(
        f"reference range: speech words it would cut {sum(r['speech_cut'] for r in results)} "
        f"on {sum(1 for r in results if r['speech_cut'])} items; loop words it would leave "
        f"{sum(r['loop_left'] for r in results)} "
        f"on {sum(1 for r in results if r['loop_left'])} items"
    )
    for _, i, toks, ra, rb, a, b in sorted(shown, reverse=True)[:show]:
        lo, hi = max(0, min(ra, a) - 6), min(len(toks), max(rb, b) + 7)
        out = []
        for k in range(lo, hi):
            w = toks[k]
            if k == a:
                w = "{" + w
            if k == ra:
                w = "[" + w
            if k == rb:
                w = w + "]"
            if k == b:
                w = w + "}"
            out.append(w)
        print(f"\nitem {i}: reference words {ra}-{rb}, exact {a}-{b}\n  " + " ".join(out))


if __name__ == "__main__":
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
    main(Path(sys.argv[1]), Path(sys.argv[2]), show)
