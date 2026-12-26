"""turns_probe_2312.py ITEM LIST_JSON: read-only on c_mv_b (0080 §4 Revision 2, fable review M3).

Whether an item's turns document builds from its raw rows today and equals the stored sidecar,
then with the labels and turn prefixes 0080 writes: where the re-render first leaves the body, and
which adjacent rows of different voices share a label after. The builder comes from a
``turns_builder`` module on the path (Common's 0076 builder, re-exported; ADR-170), as in
predict_exact_r2.py."""

import json
import re
import sys
from types import SimpleNamespace

import turns_builder as m76
from sqlalchemy import create_engine, text

ITEM = int(sys.argv[1])
LIST = json.load(open(sys.argv[2], encoding="utf-8"))
eng = create_engine("postgresql://podcast:podcast@127.0.0.1:32784/c_mv_b")
with eng.connect() as c:
    c.execute(text("set transaction read only"))
    meta = c.execute(
        text(
            "select ci.natural_id, ci.language, (select f.transcript_path"
            " from corpus.audio_fingerprints f where f.item_id = ci.item_id"
            " and f.transcript_path is not null"
            " order by f.recorded_at desc nulls last, f.digest limit 1) as transcript_path,"
            " d.document_id from corpus.content_items ci join corpus.documents d on"
            " d.item_id=ci.item_id and d.kind='transcript' and d.variant='raw' and"
            " d.supersedes_id is null where ci.item_id=:i"
        ),
        {"i": ITEM},
    ).one()
    rows = [
        SimpleNamespace(**dict(r._mapping))
        for r in c.execute(
            text(
                "select item_id, seq, start_ms, end_ms, speaker_label, text, voice_id,"
                " speaker_role, voice_type from corpus.segments where document_id=:d order by seq"
            ),
            {"d": meta.document_id},
        )
    ]
    stored = c.execute(
        text("select body from corpus.item_sidecars where item_id=:i and kind='turns'"),
        {"i": ITEM},
    ).scalar()


def built(rs):
    doc = m76.build_document(rs, meta.language, path)
    if doc is None:
        doc = m76.build_from_body_spans(rs, meta.language, path)
    return doc


path = m76.transcript_path(meta.transcript_path)
print("item", ITEM, "segments", len(rows), "language", meta.language)
before = built(rows)
print("before:", "None" if before is None else f"{len(before['turns'])} turns")
print("stored sidecar:", "none" if stored is None else f"{len(stored.get('turns', []))} turns")
if before is not None and stored is not None:
    print("stored equals built today:", stored.get("turns") == before["turns"])

vs = {v: (o or None, n or None) for ep, v, o, n, _r, _w in LIST["voices"] if ep == meta.natural_id}
print("listed voices:", vs)
after = []
for r in rows:
    d = dict(vars(r))
    if r.voice_id in vs:
        rep = vs[r.voice_id][1] or r.voice_id
        m = re.match(r"(\n*)" + re.escape(r.speaker_label or r.voice_id) + ": ", r.text or "")
        if m:
            d["text"] = m.group(1) + rep + ": " + r.text[m.end() :]
        d["speaker_label"] = rep
    after.append(SimpleNamespace(**d))
print("after:", "None" if built(after) is None else f"{len(built(after)['turns'])} turns")
body = "".join(x.text or "" for x in after)
rebuilt, _ = m76.format_diarized_screenplay_with_offsets(m76.writer_segments(after))
i = next((k for k in range(min(len(rebuilt), len(body))) if rebuilt[k] != body[k]), None)
print("after: re-render equals body:", rebuilt == body, "first difference at", i)
if i is not None:
    print("  body   :", repr(body[max(0, i - 160) : i + 80]))
    print("  render :", repr(rebuilt[max(0, i - 160) : i + 80]))
adj = [
    (a.seq, a.voice_id, b.seq, b.voice_id)
    for a, b in zip(after, after[1:])
    if a.voice_id != b.voice_id and a.speaker_label and a.speaker_label == b.speaker_label
]
print("after: adjacent rows of different voices sharing a label:", adj)
