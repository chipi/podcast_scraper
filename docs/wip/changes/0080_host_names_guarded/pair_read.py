"""pair_read.py <db> <item_id> <voice A> <voice B> <name>: pair analysis.

Are A and B one person called name? Read-only from raw segments: each voice's
talk time and span, self-introductions, how often each says name's first name
as vocative, direct hand-overs between A and B, up to 6 hand-overs (B then A,
or A then B) to read if one answers or addresses the other."""

import re
import sys

from sqlalchemy import create_engine, text

db, item, a, b, name = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
first = name.split()[0]
eng = create_engine(f"postgresql://podcast:podcast@127.0.0.1:32784/{db}")
with eng.connect() as c:
    c.execute(text("set transaction read only"))
    rows = (
        c.execute(
            text(
                "select s.seq, s.start_ms, s.end_ms, s.voice_id, "
                "s.speaker_label, s.text from corpus.segments s join "
                "corpus.documents d using (item_id, document_id) where "
                "s.item_id=:i and d.variant='raw' and d.kind='transcript' "
                "and d.supersedes_id is null order by s.seq"
            ),
            {"i": item},
        )
        .mappings()
        .all()
    )
turns: list = []
for r in rows:
    t = re.sub(
        r"^\s*" + re.escape(r["speaker_label"] or "\x00") + r":\s?", "", r["text"] or ""
    ).strip()
    if turns and turns[-1][0] == r["voice_id"]:
        turns[-1][1] += " " + t
        turns[-1][3] = r["end_ms"] or turns[-1][3]
    else:
        turns.append([r["voice_id"], t, r["start_ms"] or 0, r["end_ms"] or 0])
voc = re.compile(r"(?:^|[.?!]\s+)" + first + r",|,\s*" + first + r"\s*[.?!,]")
intro = re.compile(
    r"(?i:\b(?:i'm|i am|my name is|this is))\s+([A-Z][\w'’-]+(?:\s+[A-Z][\w'’-]+){0,2})"
)
for v in (a, b):
    mine = [t for t in turns if t[0] == v]
    talk = sum(t[3] - t[2] for t in mine) / 1000
    span = (
        min((t[2] for t in mine), default=0) / 60000,
        max((t[3] for t in mine), default=0) / 60000,
    )
    body = " ".join(t[1] for t in mine)
    print(
        f"{v}: {len(mine)} turns, {talk:.0f} s, "
        f"minutes {span[0]:.1f}-{span[1]:.1f}; intros "
        f"{intro.findall(body)[:5]}; says {first!r} as vocative "
        f"x{len(voc.findall(body))}"
    )
others = [t for t in turns if t[0] not in (a, b)]
print(f"others say {first!r} as vocative x{len(voc.findall(' '.join(t[1] for t in others)))}")
pairs = [(i, x, y) for i, (x, y) in enumerate(zip(turns, turns[1:])) if {x[0], y[0]} == {a, b}]
print(f"direct hand-overs between {a} and {b}: {len(pairs)} of {len(turns) - 1}")
step = max(1, len(pairs) // 6)
for i, x, y in pairs[::step][:6]:
    print(f"  [{x[2] / 60000:.1f}m] {x[0]}: ...{x[1][-140:]!r}")
    print(f"           {y[0]}: {y[1][:160]!r}")
