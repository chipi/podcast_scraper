"""Item 38's re-scan: Eval's loop rule (eval-data docs/wip/ASR_HALLUCINATION.md, "Rule, final") over
every ASR episode's current raw transcript rows on rhx_clone_rebuild4, read-only as corpus_ro.

The rule: a stretch of at least 15 words in which every 8-gram recurs within the previous 300
words, AND either more than 5 words per second over the stretch's audio, or a repeating unit of 10
words or fewer matching at least 60% of positions and repeated at least 5 times.

This implements the rule from its written definition; Eval's scripts are not in a repository.
Words are lowercased runs of letters, digits and apostrophes, after the segment's speaker prefix.

    python scan38.py EVAL_LIST.jsonl OUT.jsonl

Prints one line per loop found and a comparison with Eval's list. No transcript text is printed
or written: ids, seq ranges, times and counts only.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

WORD = re.compile(r"[a-z0-9']+")
PREFIX = re.compile(r"^\n?([^\n:]{1,80}): ")
N, WINDOW, MIN_LEN, MAX_WPS, MAX_UNIT, UNIT_SHARE, MIN_REPEATS = 8, 300, 15, 5.0, 10, 0.6, 5

ASR_ITEMS = text("""
SELECT DISTINCT ci.item_id, ci.natural_id, ci.duration_s, ci.served
FROM corpus.processing_manifests pm
JOIN corpus.content_items ci ON ci.natural_id = pm.episode_id
WHERE pm.stages ? 'asr' AND ci.content_type = 'podcast_episode'
""")
RAW_DOC = text("""
SELECT d.document_id FROM corpus.documents d
WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = 'raw'
  AND NOT EXISTS (SELECT 1 FROM corpus.documents n WHERE n.supersedes_id = d.document_id)
ORDER BY d.version DESC LIMIT 1
""")
SEGS = text("""
SELECT seq, start_ms, end_ms, text, speaker_label FROM corpus.segments
WHERE item_id = :i AND document_id = :d ORDER BY seq
""")


def words_of(segs):
    """[(word, seq, start_ms, end_ms)] in order, the speaker prefix taken off each segment."""
    out = []
    for seq, start, end, body, label in segs:
        body = body or ""
        m = PREFIX.match(body)
        if m and (label is None or m.group(1) == label):
            body = body[m.end() :]
        out.extend((w, seq, start, end) for w in WORD.findall(body.lower()))
    return out


def loops(words):
    """Each stretch the rule flags: (first word index, last word index, words, w/s, unit, share)."""
    toks = [w for w, *_ in words]
    seen = defaultdict(list)
    rep = [False] * len(toks)
    for i in range(len(toks) - N + 1):
        gram = tuple(toks[i : i + N])
        rep[i] = any(i - WINDOW <= j < i for j in seen[gram])
        seen[gram].append(i)
    found, i = [], 0
    while i < len(rep):
        if not rep[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(rep) and rep[j + 1]:
            j += 1
        first, last = i, j + N - 1
        length = last - first + 1
        if length >= MIN_LEN:
            start = words[first][2]
            end = words[last][3]
            secs = (
                ((end or 0) - (start or 0)) / 1000.0 if start is not None and end is not None else 0
            )
            wps = length / secs if secs > 0 else float("inf")
            unit, share = None, 0.0
            for p in range(1, MAX_UNIT + 1):
                if length // p < MIN_REPEATS:
                    break
                hits = sum(toks[k] == toks[k - p] for k in range(first + p, last + 1))
                s = hits / max(1, length - p)
                if s >= UNIT_SHARE:
                    unit, share = p, s
                    break
            if wps > MAX_WPS or unit is not None:
                found.append((first, last, length, wps, unit, share))
        i = j + 1
    return found


def main(eval_list: str, out_path: str) -> int:
    expected = {}
    for line in Path(eval_list).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        expected[rec["item_id"]] = rec
    engine = create_engine(ro38.url())
    results = []
    with engine.connect() as conn:
        if conn.execute(text("SELECT current_database()")).scalar_one() != ro38.DB:
            raise SystemExit("wrong database")
        conn.execute(text("SET TRANSACTION READ ONLY"))
        items = conn.execute(ASR_ITEMS).all()
        for item_id, natural_id, duration_s, served in items:
            doc = conn.execute(RAW_DOC, {"i": item_id}).scalar_one_or_none()
            if doc is None:
                continue
            words = words_of(conn.execute(SEGS, {"i": item_id, "d": doc}).all())
            for first, last, length, wps, unit, share in loops(words):
                start_ms, end_ms = words[first][2], words[last][3]
                dur_ms = (duration_s or 0) * 1000
                where = (
                    "past_end"
                    if dur_ms and end_ms and end_ms > dur_ms
                    else (
                        "end"
                        if dur_ms and start_ms is not None and start_ms >= 0.95 * dur_ms
                        else "mid"
                    )
                )
                results.append(
                    {
                        "item_id": item_id,
                        "natural_id": natural_id,
                        "served": served,
                        "document_id": doc,
                        "raw_seq": [words[first][1], words[last][1]],
                        "start_s": None if start_ms is None else start_ms / 1000,
                        "end_s": None if end_ms is None else end_ms / 1000,
                        "words": length,
                        "wps": None if wps == float("inf") else round(wps, 2),
                        "unit": unit,
                        "unit_share": round(share, 3),
                        "where": where,
                    }
                )
        conn.rollback()
    engine.dispose()
    Path(out_path).write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    found = {r["item_id"] for r in results}
    exp = set(expected)
    by_where: defaultdict[str, int] = defaultdict(int)
    for r in results:
        by_where[r["where"]] += 1
    print(
        f"ASR items scanned {len(items)}; loops {len(results)} on {len(found)} items; "
        f"served {len({r['item_id'] for r in results if r['served']})}; by where {dict(by_where)}; "
        f"words {sum(r['words'] for r in results)}"
    )
    print(
        f"vs Eval's list ({len(exp)} items): both {len(found & exp)}, "
        f"only here {len(found - exp)}, only Eval's {len(exp - found)}"
    )
    print("only here:", sorted(found - exp)[:40])
    print("only Eval's:", sorted(exp - found)[:40])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
