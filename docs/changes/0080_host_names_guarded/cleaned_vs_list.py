"""cleaned_vs_list.py <db> <list.json>: read-only per-item analysis.

Per listed item: source_segment_id coverage on raw and cleaned; raw vs
cleaned turn-label counts. Align raw turns to cleaned by difflib on turn
texts (labels stripped). Per listed voice: raw turns matched to cleaned
turn — how many cleaned prefixes say NEW name, OLD, or something else.
Totals at end."""

import difflib
import json
import re
import sys
from collections import Counter

from sqlalchemy import create_engine, text

TURN = re.compile(r"(?:^|\n)([^\n:]{1,60}):")
db, path = sys.argv[1], sys.argv[2]
data = json.load(open(path, encoding="utf-8"))
by_ep: dict = {}
for ep, v, old, new, role, _w in data["voices"]:
    by_ep.setdefault(ep, {})[v] = (old or None, new or None)
eng = create_engine(f"postgresql://podcast:podcast@127.0.0.1:32784/{db}")
tot: Counter = Counter()


def turns(rows, voiced):
    """(label, voice or None, text of the turn) per turn prefix, text up to the next prefix."""
    out = []
    for r in rows:
        t = r["text"] or ""
        ms = list(TURN.finditer(t))
        if not ms:
            if out:
                out[-1][2] += t
            continue
        if ms[0].start() > 0 and out:
            out[-1][2] += t[: ms[0].start()]
        for i, m in enumerate(ms):
            end = ms[i + 1].start() if i + 1 < len(ms) else len(t)
            out.append([m.group(1), r["voice_id"] if voiced else None, t[m.end() : end]])
    return out


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower())


with eng.connect() as c:
    c.execute(text("set transaction read only"))
    for ep, vs in sorted(by_ep.items()):
        item = c.execute(
            text("select item_id from corpus.content_items where natural_id=:n and served=1"),
            {"n": ep},
        ).scalar()
        docs: dict = dict(
            c.execute(
                text(
                    "select variant, document_id from corpus.documents "
                    "where item_id=:i and kind='transcript' and "
                    "supersedes_id is null"
                ),
                {"i": item},
            ).all()
        )
        rows = {}
        for var in ("raw", "cleaned"):
            rows[var] = (
                c.execute(
                    text(
                        "select seq, voice_id, speaker_label, "
                        "source_segment_id, text from corpus.segments "
                        "where document_id=:d order by seq"
                    ),
                    {"d": docs[var]},
                )
                .mappings()
                .all()
            )
        src = sum(1 for r in rows["cleaned"] if r["source_segment_id"] is not None)
        tot["cleaned_with_source_segment_id"] += src
        tot["cleaned_segments"] += len(rows["cleaned"])
        rt, ct = turns(rows["raw"], True), turns(rows["cleaned"], False)
        tot["raw_turns"] += len(rt)
        tot["cleaned_turns"] += len(ct)
        # Merge raw consecutive same-voice turns? keep as is; align on
        # normalised first 60 chars of each turn.
        a = [norm(x[2])[:80] for x in rt]
        b = [norm(x[2])[:80] for x in ct]
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        pairs = {}
        for i, j in (
            (i, j)
            for tag, i1, i2, j1, j2 in sm.get_opcodes()
            if tag in ("equal", "replace")
            for i, j in zip(range(i1, i2), range(j1, j2))
        ):
            if difflib.SequenceMatcher(None, a[i], b[j]).ratio() >= 0.6:
                pairs[i] = j
        line: Counter = Counter()
        for i, (lab, voice, _t) in enumerate(rt):
            if voice not in vs:
                if i in pairs:
                    line["unlisted_same" if ct[pairs[i]][0] == lab else "unlisted_differs"] += 1
                continue
            old, new = vs[voice]
            line["listed_turns"] += 1
            if i not in pairs:
                line["listed_unmatched"] += 1
                continue
            cl = ct[pairs[i]][0]
            line[
                (
                    "cleaned_says_new"
                    if cl == (new or voice)
                    else "cleaned_says_old" if cl == (old or voice) else "cleaned_other"
                )
            ] += 1
        tot.update(line)
        print(f"{item:5} raw_turns={len(rt):4} cleaned_turns={len(ct):4} src={src} {dict(line)}")
print("TOTAL", dict(tot))
