"""cleaned_map.py <db> <list.json>: map cleaned turns after 0080 (read-only).

Per listed item, every cleaned turn prefix label that a raw voice holds
(label or voice id) is mapped to its target after 0080:
- by label: every raw voice holds label has one target (listed: new name or
  voice id; unlisted: the label)
- else by text: cleaned turn aligned to raw turn (difflib on texts), voice
  gives target
- else unmapped: evidence to choose voice is missing
Counts per class, per item with unmapped, totals, prefixes that change."""

import difflib
import json
import re
import sys
from collections import Counter, defaultdict

from sqlalchemy import create_engine, text

TURN = re.compile(r"(?:^|\n)([^\n:]{1,60}):")
db, path = sys.argv[1], sys.argv[2]
data = json.load(open(path, encoding="utf-8"))
by_ep: defaultdict = defaultdict(dict)
for ep, v, old, new, role, _w in data["voices"]:
    by_ep[ep][v] = (old or None, new or None)
eng = create_engine(f"postgresql://podcast:podcast@127.0.0.1:32784/{db}")
tot: Counter = Counter()


def turns(rows, voiced):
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
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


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
        raw = (
            c.execute(
                text(
                    "select seq, voice_id, speaker_label, text from "
                    "corpus.segments where document_id=:d order by seq"
                ),
                {"d": docs["raw"]},
            )
            .mappings()
            .all()
        )
        cln = (
            c.execute(
                text(
                    "select seq, voice_id, speaker_label, text from "
                    "corpus.segments where document_id=:d order by seq"
                ),
                {"d": docs["cleaned"]},
            )
            .mappings()
            .all()
        )
        holders = defaultdict(set)
        for r in raw:
            if r["voice_id"]:
                holders[r["speaker_label"] or r["voice_id"]].add(r["voice_id"])
                holders[r["voice_id"]].add(r["voice_id"])

        def target(v, label):
            if v in vs:
                return vs[v][1] or v
            return label

        rt, ct = turns(raw, True), turns(cln, False)
        a, b = [norm(x[2])[:120] for x in rt], [norm(x[2])[:120] for x in ct]
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        aligned = {}
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("equal", "replace"):
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    if a[i] and difflib.SequenceMatcher(None, a[i], b[j]).ratio() >= 0.6:
                        aligned[j] = i
        line: Counter = Counter()
        for j, (lab, _v, _t) in enumerate(ct):
            if lab not in holders:
                continue
            line["prefixes_known"] += 1
            targets = {target(v, lab) for v in holders[lab]}
            if len(targets) == 1:
                tgt, how = next(iter(targets)), "by_label"
            elif j in aligned and rt[aligned[j]][1] in holders[lab]:
                tgt, how = target(rt[aligned[j]][1], lab), "by_text"
            else:
                tgt, how = None, "unmapped"
            line[how] += 1
            if tgt is not None and tgt != lab:
                line["changes"] += 1
            if how == "unmapped":
                line[f"unmapped:{lab}|{sorted(holders[lab])}"] += 1
        tot.update({k: v for k, v in line.items() if not k.startswith("unmapped:")})
        if line["unmapped"]:
            print(item, dict(line))
print("TOTAL", dict(tot))
