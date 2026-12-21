"""Per item 0072 writes: do the cleaned transcript's turn-prefix labels, in order, equal the raw
transcript's (before the change)? Where they do, each cleaned turn takes its raw turn's voice.
Read only. Usage: align_cleaned.py DB_URL PENDING_ITEMS_FILE (natural ids, one per line)."""

import re
import sys
from collections import Counter
from typing import Any

from sqlalchemy import create_engine, text

PREFIX = re.compile(r"(?:^|\n)([^\n:]{1,60}):")
db_url, items_file = sys.argv[1], sys.argv[2]
eps = [line.strip() for line in open(items_file) if line.strip()]
C: Counter[str] = Counter()
with create_engine(db_url).connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    for ep in eps:
        seqs: dict[str, Any] = {}
        for variant in ("raw", "cleaned"):
            rows = conn.execute(
                text(
                    "select s.text, s.voice_id from corpus.content_items c join"
                    " corpus.documents d on d.item_id=c.item_id and"
                    " d.kind='transcript' and d.variant=:v and"
                    " d.supersedes_id is null join corpus.segments s on"
                    " s.document_id=d.document_id where c.natural_id=:n and"
                    " c.served=1 order by s.seq"
                ),
                {"v": variant, "n": ep},
            ).all()
            seqs[variant] = rows
        known = {r.voice_id for r in seqs["raw"] if r.voice_id}
        for r in conn.execute(
            text(
                "select distinct s.speaker_label from corpus.content_items c join"
                " corpus.documents d on d.item_id=c.item_id and"
                " d.kind='transcript' and d.variant='raw' and"
                " d.supersedes_id is null join corpus.segments s on"
                " s.document_id=d.document_id where c.natural_id=:n and"
                " s.speaker_label is not null"
            ),
            {"n": ep},
        ).all():
            known.add(r[0])
        for variant in ("raw", "cleaned"):
            seq_tuples = [
                (m.group(1), r.voice_id)
                for r in seqs[variant]
                for m in PREFIX.finditer(r.text)
                if m.group(1) in known
            ]
            seqs[variant] = seq_tuples
        raw_labels = [lab for lab, _ in seqs["raw"]]
        cl_labels = [lab for lab, _ in seqs["cleaned"]]
        if not cl_labels:
            C["items: no cleaned turns"] += 1
        elif raw_labels == cl_labels:
            C["items: cleaned turn labels equal raw's, in order"] += 1
            C["  cleaned turns in those items"] += len(cl_labels)
        else:
            C["items: sequences differ"] += 1
            print(ep, "raw", len(raw_labels), "cleaned", len(cl_labels))
    conn.rollback()
for k in sorted(C):
    print(f"{C[k]:>6}  {k}")
