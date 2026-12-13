"""vocative_neighbours.py <db> <item_id> <first name>: vocative analysis.

Every turn saying ", Name" / "Name," as vocative with voice of turns before
and after, so addressee can be read (read-only, raw segments)."""

import re
import sys

from sqlalchemy import create_engine, text

db, item, first = sys.argv[1], int(sys.argv[2]), sys.argv[3]
eng = create_engine(f"postgresql://podcast:podcast@127.0.0.1:32784/{db}")
with eng.connect() as c:
    c.execute(text("set transaction read only"))
    rows = c.execute(
        text(
            "select s.voice_id, s.speaker_label, s.text, s.start_ms "
            "from corpus.segments s join corpus.documents d "
            "using (item_id, document_id) where s.item_id=:i and "
            "d.variant='raw' and d.kind='transcript' and d.supersedes_id "
            "is null order by s.seq"
        ),
        {"i": item},
    ).all()
turns: list = []
for v, label, t, ms in rows:
    t = re.sub(r"^\s*" + re.escape(label or "\x00") + r":\s?", "", t or "").strip()
    if turns and turns[-1][0] == v:
        turns[-1][1] += " " + t
    else:
        turns.append([v, t, ms or 0])
voc = re.compile(
    r"[^.?!]{0,80}(?:(?:^|[.?!]\s+)" + first + r",|,\s*" + first + r"\s*[.?!,])[^.?!]{0,60}"
)
for i, (v, t, ms) in enumerate(turns):
    for m in voc.finditer(t):
        before = turns[i - 1][0] if i else None
        after = turns[i + 1][0] if i + 1 < len(turns) else None
        nxt = turns[i + 1][1][:100] if i + 1 < len(turns) else ""
        print(f"[{ms / 60000:.1f}m] {v} (after {before}, before {after}): {m.group(0).strip()!r}")
        print(f"         next {after}: {nxt!r}")
