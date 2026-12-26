"""For every item in a 0082 list: does each dropped ad-free seq have a kept raw segment at the same
(start_ms, end_ms) whose body equals the ad-free body once an inline 'Label: ' is stripped (a
false drop from the body rule), or is it a real drop? LIST and OUT come from the environment."""

import json
import os
import re
import sys
from collections import Counter
from typing import Dict, List, Tuple

from sqlalchemy import create_engine, text

from podcast_scraper import stage_hooks
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations.m0082_adfree_cut_on_rows import _labels_and_bodies

LIST = json.load(open(os.environ["LIST"]))
conn = create_engine(normalize_url(sys.argv[2])).connect()
conn.execute(text("SET default_transaction_read_only = on"))
INL = re.compile(r"^([^\n:]{1,80}): ")
SERVED = text(
    """SELECT d.document_id FROM corpus.documents d JOIN corpus.content_items i USING(item_id)
 WHERE i.natural_id = :n AND d.kind='transcript' AND d.variant=:v
 AND NOT EXISTS (SELECT 1 FROM corpus.documents s WHERE s.supersedes_id = d.document_id)"""
)
out: Dict[str, Dict[str, List[int]]] = {}
tot: Counter[str] = Counter()
for e in LIST["items"]:
    n = e["item"]
    item = conn.execute(
        text("select item_id from corpus.content_items where natural_id=:n"), {"n": n}
    ).scalar_one()
    rd = conn.execute(SERVED, {"n": n, "v": "raw"}).scalar_one()
    ad = conn.execute(SERVED, {"n": n, "v": "adfree"}).scalar_one()
    raw = conn.execute(
        text(
            "SELECT seq, text, start_ms, end_ms, voice_id, speaker_label FROM corpus.segments"
            " WHERE item_id=:i AND document_id=:d ORDER BY seq"
        ),
        {"i": item, "d": rd},
    ).all()
    adf = conn.execute(
        text(
            "SELECT seq, text, start_ms, end_ms FROM corpus.segments"
            " WHERE item_id=:i AND document_id=:d ORDER BY seq"
        ),
        {"i": item, "d": ad},
    ).all()
    answer = stage_hooks.adfree_cut_from_rows(raw)
    if answer is None:
        sys.exit(f"{n}: the hook gave no cut")
    kept = answer[0]
    keep = set(kept)
    _, rb = _labels_and_bodies([r.text for r in raw])
    by_time: Dict[Tuple[int, int], List[str]] = {}
    for k, r in enumerate(raw):
        if r.seq in keep:
            by_time.setdefault((r.start_ms, r.end_ms), []).append(rb[k].strip())
    false_drop, real = [], []
    for q in e["dropped_seqs"]:
        s = adf[q]
        cands = by_time.get((s.start_ms, s.end_ms), [])
        stripped = INL.sub("", s.text.lstrip(" \n"), count=1).strip()
        if s.text.strip() in cands or stripped in cands:
            false_drop.append(q)
        else:
            real.append(q)
    out[n] = {"false": false_drop, "real": real}
    tot["items"] += 1
    tot["dropped"] += len(e["dropped_seqs"])
    tot["false_drops"] += len(false_drop)
    tot["real_drops"] += len(real)
    tot["items_all_false"] += bool(false_drop) and not real
    tot["items_some_false"] += bool(false_drop)
    tot["items_some_false_some_real"] += bool(false_drop) and bool(real)
json.dump(out, open(os.environ["OUT"], "w"), indent=0)
print(json.dumps(dict(tot)))
