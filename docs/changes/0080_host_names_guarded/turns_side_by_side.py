"""turns_side_by_side.py READ_URL ITEM [FROM TO]: read-only. Item ITEM's raw turns and cleaned turns
(``align0080.turns``) with ``align0080.align``'s pairs, for reading a pairing against raw by hand
(0080 Revision 2, second step-5 read, condition 2d). One line per cleaned turn: its index, seq,
label and text, then the raw turn it is paired with (index, seq, label, voice, ratio, margin and
text), or "unaligned". Then the raw turns no cleaned turn is paired with. FROM/TO limit the cleaned
turn indices."""

import sys

import align0080 as al
from sqlalchemy import create_engine, text

eng = create_engine(sys.argv[1])
item = int(sys.argv[2])
lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 10**9)
with eng.connect() as c:
    c.execute(text("set transaction read only"))
    docs: dict[str, int] = dict(
        c.execute(
            text(
                "select kind_variant, document_id from ("
                " select coalesce(variant, 'raw') as kind_variant, document_id"
                " from corpus.documents where item_id=:i and kind='transcript'"
                " and supersedes_id is null) d"
            ),
            {"i": item},
        ).all()
    )
    raw = c.execute(
        text("select seq, voice_id, text from corpus.segments where document_id=:d order by seq"),
        {"d": docs["raw"]},
    ).all()
    cleaned = c.execute(
        text("select seq, null, text from corpus.segments where document_id=:d order by seq"),
        {"d": docs["cleaned"]},
    ).all()
rt = al.turns([tuple(r) for r in raw])
ct = al.turns([tuple(r) for r in cleaned])
pairs = al.align(rt, ct)
print(f"item {item}: raw turns {len(rt)}, cleaned turns {len(ct)}, pairs {len(pairs)}")
for j, (lab, _v, seq, k, t) in enumerate(ct):
    if not lo <= j <= hi:
        continue
    p = pairs.get(j)
    print(f"C{j} seq {seq}.{k} {lab!r}: {t.strip()[:160]!r}")
    if p is None:
        print("    unaligned")
    else:
        r = rt[p.raw]
        print(
            f"    R{p.raw} seq {r[2]}.{r[3]} {r[0]!r} voice {r[1]} ratio {p.ratio:.2f}"
            f" margin {p.margin:+.2f}: {r[4].strip()[:160]!r}"
        )
used = {p.raw for p in pairs.values()}
print("raw turns not paired:", len([i for i in range(len(rt)) if i not in used]))
