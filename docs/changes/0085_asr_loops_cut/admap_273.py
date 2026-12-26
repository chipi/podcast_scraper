"""0085: item 273's stale ad map, from stored evidence. Read-only; offsets and counts, no text.

The map (built before 0080 renamed 228 raw speaker labels) has one pre-roll range ``[0, 88)``.
This answers, from 0080's segment receipts and the served rows:
- in the raw body 0080 started from, is 88 a segment boundary, and at which seq;
- in today's raw body, where is that seq's boundary;
- is today's ad-free body exactly today's raw body without ``[0, that boundary)``, and is that
  the only prefix length that makes it so;
- did any receipt touch the segments before that seq other than by a label rename.

    python admap_273.py
"""

import ro38
from sqlalchemy import create_engine, text

ITEM = 273
DOC = text("""SELECT d.document_id FROM corpus.documents d
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = :v
      AND NOT EXISTS (SELECT 1 FROM corpus.documents x WHERE x.supersedes_id = d.document_id)""")
SEGS = text("SELECT seq, text FROM corpus.segments WHERE document_id = :d ORDER BY seq")
SEG_RECEIPTS = text("""SELECT m.natural_id, r.before, r.after FROM corpus.migration_receipts r
    JOIN corpus.corpus_migrations m ON m.migration_id = r.migration_id
    WHERE r.target_table = 'segments' AND (coalesce(r.before, r.after)->>'document_id')::bigint = :d
    ORDER BY r.run_id, r.seq""")


def starts(texts):
    out = [0]
    for t in texts:
        out.append(out[-1] + len(t))
    return out


def main() -> None:
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        raw_d = c.execute(DOC, {"i": ITEM, "v": "raw"}).scalar_one()
        ad_d = c.execute(DOC, {"i": ITEM, "v": "adfree"}).scalar_one()
        raw = {s: t or "" for s, t in c.execute(SEGS, {"d": raw_d})}
        adfree = [t or "" for _s, t in c.execute(SEGS, {"d": ad_d})]
        receipts = list(c.execute(SEG_RECEIPTS, {"d": raw_d}))
        c.rollback()
    engine.dispose()
    names = sorted({r.natural_id for r in receipts})
    print(f"raw doc {raw_d}: {len(raw)} segments; segment receipts from {names}")
    # Rebuild the raw body each migration started from, latest first, from the receipts' before.
    old = dict(raw)
    for r in reversed(receipts):
        before, after = r.before, r.after
        if after is not None and before is not None and before["seq"] != after["seq"]:
            print(f"  {r.natural_id}: a receipt moved seq {before['seq']} -> {after['seq']}")
        if before is None:
            old.pop(after["seq"], None)
        else:
            old[before["seq"]] = before.get("text") or ""
    for natural in names:
        n = sum(1 for r in receipts if r.natural_id == natural)
        touched = sorted((r.before or r.after)["seq"] for r in receipts if r.natural_id == natural)[
            :5
        ]
        print(f"  {natural}: {n} receipts, first seqs {touched}")
    old_texts = [old[s] for s in sorted(old)]
    new_texts = [raw[s] for s in sorted(raw)]
    os_, ns = starts(old_texts), starts(new_texts)
    print(f"oldest raw length {os_[-1]} (map says 65977); today's {ns[-1]} (66307)")
    if 88 in os_:
        k = os_.index(88)
        print(f"88 is the boundary before old seq {k}; today that boundary is at {ns[k]}")
    else:
        k = max(i for i, b in enumerate(os_) if b < 88)
        print(
            f"88 is {88 - os_[k]} character(s) into old seq {k} (which starts at {os_[k]});"
            f" today seq {k} starts at {ns[k]}, so the same point is {ns[k] + 88 - os_[k]}"
        )
        k += 1
    body, ad = "".join(new_texts), "".join(adfree)
    fits = [j for j in range(0, min(len(body), 400)) if body[j:] == ad]
    print(f"prefix lengths p with ad-free == raw[p:]: {fits}")
    if k is not None:
        changed = [
            (r.natural_id, (r.before or {}).get("seq"))
            for r in receipts
            if (r.before or r.after)["seq"] < k
        ]
        print(f"receipts on seqs before {k}: {changed}")
        same_labels = all(
            (r.before or {}).get("speaker_label") != (r.after or {}).get("speaker_label")
            or (r.before or {}).get("text") == (r.after or {}).get("text")
            for r in receipts
            if (r.before or r.after)["seq"] < k
        )
        print(f"each of those is a label rename or leaves the text: {same_labels}")


if __name__ == "__main__":
    main()
