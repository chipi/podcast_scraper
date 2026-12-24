"""0085 amendment measures, read-only on the clone; prints ids and counts, never text.

1. Ad maps: for each item, ``source_length`` against the raw body's length; on a mismatch, the
   raw document's version and change kind, and whether 0082 cut the item. For each excised range,
   whether the raw body's characters ``[a, b)`` equal the map's ``excised_texts`` entry; and
   whether a range or a pre/post-roll point meets the raw characters the cut removes.
2. Word timings on the cut's trimmed raw segments: the timing words' ``norm_words`` against the
   segment's spoken words (label prefix off); then, by an in-order diff of the segment's spoken
   words before and after the cut, how many timing words are wholly cut, wholly kept, or split.
3. The ``turns`` sidecar: does each turn's ``char_start``/``char_end`` lie inside the raw
   character range of its ``segment_idx`` segments?

    python surface_checks.py LOOPS_DIR
"""

import difflib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

DOC = text("""SELECT d.document_id, d.version, d.change_kind FROM corpus.documents d
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = :v
      AND NOT EXISTS (SELECT 1 FROM corpus.documents x WHERE x.supersedes_id = d.document_id)""")
SEGS = text("""SELECT seq, text, start_ms, end_ms, speaker_label FROM corpus.segments
    WHERE item_id = :i AND document_id = :d ORDER BY seq""")
CUT_0082 = text("""SELECT count(*) FROM corpus.migration_receipts r
    JOIN corpus.corpus_migrations m ON m.migration_id = r.migration_id
    WHERE m.natural_id = '0082_adfree_cut_on_rows' AND r.target_table = 'content_items'
      AND r.target_key LIKE :k""")
ADMAP = text("SELECT body FROM corpus.podcast_ad_maps WHERE item_id = :i")
TIMINGS = text(
    "SELECT words FROM corpus.podcast_word_timings WHERE item_id = :i AND document_id = :d"
)
TURNS = text("SELECT body FROM corpus.item_sidecars WHERE item_id = :i AND kind = 'turns'")
ROLL_POINTS = ("preroll_cut_end", "postroll_cut_start")


class Tally:
    def __init__(self) -> None:
        self.n: Counter = Counter()
        self.mismatched: List[tuple] = []
        self.unaligned: List[tuple] = []
        self.split: List[tuple] = []
        self.overlaps: List[tuple] = []


def spoken(seg: asr_loops.Segment, body: str) -> List[str]:
    s = asr_loops.Segment(seg.seq, body, seg.start_ms, seg.end_ms, seg.label)
    words: List[str] = asr_loops.norm_words(body[s.label_end :])
    return words


def removed_spans(rows: Sequence[Any], final: Dict[int, Optional[str]]) -> List[Tuple[int, int]]:
    """The raw characters the cut removes, as ``[a, b)`` spans of the stored raw body."""
    out, pos = [], 0
    for r in rows:
        t0, t1 = r.text or "", final.get(r.seq)
        if t1 is None:
            out.append((pos, pos + len(t0)))
        elif t1 != t0:
            ops = difflib.SequenceMatcher(a=t0, b=t1, autojunk=False).get_opcodes()
            out += [(pos + a1, pos + a2) for op, a1, a2, _b1, _b2 in ops if op != "equal"]
        pos += len(t0)
    return out


def check_admap(c: Any, i: int, raw_doc: Any, body: str, removed: list, t: Tally) -> None:
    am = c.execute(ADMAP, {"i": i}).scalar_one_or_none()
    if am is None:
        return
    if am.get("source_length") != len(body):
        cut82 = c.execute(CUT_0082, {"k": f"%{i}%"}).scalar_one()
        t.mismatched.append(
            (i, am.get("source_length"), len(body), raw_doc.version, raw_doc.change_kind, cut82)
        )
    ranges = am.get("excised_ranges") or []
    texts = am.get("excised_texts") or []
    for k, (a, b, *_rest) in enumerate(ranges):
        t.n[f"excised range is raw[a:b]: {k < len(texts) and body[a:b] == texts[k]}"] += 1
    hits = [k for k, (a, b, *_r) in enumerate(ranges) if any(x < b and a < y for x, y in removed)]
    points = [
        p
        for p in ROLL_POINTS
        if isinstance(am.get(p), int) and any(x < am[p] < y for x, y in removed)
    ]
    if hits or points:
        t.overlaps.append((i, hits, points))


def timing_split(tw: List[list], before: list, after: list) -> Optional[Tuple[int, ...]]:
    """``(wholly cut, wholly kept, split, empty inside a cut, empty outside, empty at an edge)``
    timing words, or None when the diff is not deletes. An empty word normalises to no spoken
    word (a punctuation token); it is inside a cut when the nearest worded neighbours on both
    sides are cut, outside when neither is, and at an edge otherwise."""
    ops = difflib.SequenceMatcher(a=before, b=after, autojunk=False).get_opcodes()
    if any(op not in ("equal", "delete") for op, *_ in ops):
        return None
    gone = {k for op, a1, a2, _b1, _b2 in ops if op == "delete" for k in range(a1, a2)}
    cut = kept = parted = pos = 0
    states: List[Optional[bool]] = []
    for ws in tw:
        span = set(range(pos, pos + len(ws)))
        pos += len(ws)
        if span and span <= gone:
            cut += 1
            states.append(True)
        elif span and not span & gone:
            kept += 1
            states.append(False)
        elif span:
            parted += 1
            states.append(False)
        else:
            states.append(None)
    empty = [0, 0, 0]
    for k, s in enumerate(states):
        if s is not None:
            continue
        left = next((x for x in reversed(states[:k]) if x is not None), None)
        right = next((x for x in states[k + 1 :] if x is not None), None)
        sides = {x for x in (left, right) if x is not None}
        empty[0 if sides == {True} else 1 if sides <= {False} else 2] += 1
    return (cut, kept, parted, *empty)


def check_timings(c: Any, i: int, raw_doc: Any, segs: list, res: Any, t: Tally) -> None:
    orig = {s.seq: s for s in segs}
    final = {s.seq: s.text for s in res.segments}
    wt = c.execute(TIMINGS, {"i": i, "d": raw_doc.document_id}).scalar_one_or_none()
    trimmed = {q for rnd in res.rounds for q, x in rnd.plan.items() if x is not None}
    for q in sorted(q for q in trimmed if final.get(q) is not None):
        t.n["trimmed segments"] += 1
        if wt is None:
            t.n["trimmed, item has no word timings"] += 1
            continue
        tw = [asr_loops.norm_words(str(w[2])) for w in wt[q]]
        before = spoken(orig[q], orig[q].text or "")
        if [x for ws in tw for x in ws] != before:
            t.unaligned.append((i, q))
            continue
        t.n["trimmed, timing words reproduce the spoken words"] += 1
        split = timing_split(tw, before, spoken(orig[q], final[q] or ""))
        if split is None:
            t.unaligned.append((i, q, "diff"))
            continue
        t.n["timing words wholly cut"] += split[0]
        t.n["timing words wholly kept"] += split[1]
        t.n["empty timing words inside a cut"] += split[3]
        t.n["empty timing words outside a cut"] += split[4]
        t.n["empty timing words at a cut's edge"] += split[5]
        if split[2]:
            t.split.append((i, q, split[2]))


def check_turns(c: Any, i: int, rows: Sequence[Any], t: Tally) -> None:
    turns = c.execute(TURNS, {"i": i}).scalar_one_or_none()
    if not turns:
        return
    starts, pos = [], 0
    for r in rows:
        starts.append(pos)
        pos += len(r.text or "")
    agree = True
    for turn in turns.get("turns") or []:
        idx = turn.get("segment_idx") or []
        idx = idx if isinstance(idx, list) else [idx]
        if not idx or turn.get("char_start") is None:
            continue
        lo, hi = starts[idx[0]], starts[idx[-1]] + len(rows[idx[-1]].text or "")
        agree &= lo <= turn["char_start"] <= turn["char_end"] <= hi
    t.n[f"turns char span inside its raw segments: {agree}"] += 1


def main(loops_dir: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    scan = {
        r["item_id"]: r
        for r in map(json.loads, (loops_dir / "scan2.jsonl").read_text().splitlines())
    }
    engine = create_engine(ro38.url())
    t = Tally()
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in ids:
            raw_doc = c.execute(DOC, {"i": i, "v": "raw"}).one()
            rows = c.execute(SEGS, {"i": i, "d": raw_doc.document_id}).all()
            segs = [
                asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label)
                for r in rows
            ]
            res = asr_loops.cut_until_clear(segs, scan[i]["duration_s"] or 0)
            final = {s.seq: s.text for s in res.segments}
            body = "".join(r.text or "" for r in rows)
            check_admap(c, i, raw_doc, body, removed_spans(rows, final), t)
            check_timings(c, i, raw_doc, segs, res, t)
            check_turns(c, i, rows, t)
        c.rollback()
    engine.dispose()
    for k, v in sorted(t.n.items()):
        print(k, v)
    print(
        "ad maps whose source_length is not the raw length (item, map, raw, version, kind, 0082):"
    )
    for m in t.mismatched:
        print(" ", m)
    print("trimmed segments whose timing words do not align:", t.unaligned)
    print("trimmed segments with a timing word split by the cut (item, seq, words):", t.split)
    print(
        "ad maps whose excised range or roll point meets a cut (item, ranges, points):", t.overlaps
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
