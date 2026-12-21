"""0080's prediction (§4), read-only SQL over the frozen list.

Independent of the migration's code. Usage: predict.py DB_URL LIST_JSON.
Prints one line per count."""

import json
import sys
from collections import Counter, defaultdict

from sqlalchemy import create_engine, text

from podcast_scraper.identity.slugify import person_id

engine = create_engine(sys.argv[1])
data = json.load(open(sys.argv[2], encoding="utf-8"))
listed = [
    (ep, v, old or None, new or None, role or None) for ep, v, old, new, role, _w in data["voices"]
]
CUR = (
    " from corpus.segments s join corpus.documents d on d.document_id=s.document_id"
    " and d.item_id=s.item_id and d.kind='transcript' and d.supersedes_id is null"
)
n: Counter = Counter()
with engine.connect() as c:
    c.execute(text("set transaction read only"))
    item_of: dict = {}
    for ep in {x[0] for x in listed}:
        item_of[ep] = c.execute(
            text("select item_id from corpus.content_items where natural_id=:n and served=1"),
            {"n": ep},
        ).scalar()
    n["items_not_served"] = sum(1 for i in item_of.values() if i is None)
    voices: defaultdict = defaultdict(dict)
    for ep, v, old, new, role in listed:
        item = item_of[ep]
        labels = {
            r[0]
            for r in c.execute(
                text(
                    "select distinct s.speaker_label"
                    + CUR
                    + " and d.variant='raw' where s.item_id=:i and s.voice_id=:v"
                ),
                {"i": item, "v": v},
            )
        }
        if labels == ({new} if new else labels & {v, None}):
            n["voices_as_listed"] += 1
        elif labels == ({old} if old else labels & {v, None}):
            n["voices_to_write"] += 1
            voices[item][v] = (old, new, role)
        else:
            n["voices_refused"] += 1
            print("REFUSED", ep, v, sorted(map(str, labels)))
        if new:
            ent = c.execute(
                text("select entity_id from corpus.entities where natural_id=:n"),
                {"n": person_id(new)},
            ).scalar()
            n["new_names_without_entity"] += int(ent is None)
    n["items_to_write"] = len(voices)
    for item, vs in voices.items():
        for variant in ("raw", "adfree"):
            rewritten_docs = set()
            for doc, seq, voice, label, t in c.execute(
                text(
                    "select s.document_id, s.seq, s.voice_id, s.speaker_label, s.text"
                    + CUR
                    + " and d.variant=:var where s.item_id=:i and s.voice_id = any(:vs)"
                ),
                {"i": item, "var": variant, "vs": list(vs)},
            ):
                old, new, _role = vs[voice]
                n[f"segments_{variant}"] += 1
                if not new:
                    n[f"segments_{variant}_unnamed"] += 1
                was = label or voice
                k = int(t.startswith(f"{was}:")) + t.count(f"\n{was}:")
                if k > 1:
                    n["segments_two_prefixes"] += 1
                elif k == 1:
                    n[f"segments_{variant}_text_rewritten"] += 1
                    rewritten_docs.add(doc)
            n[f"documents_{variant}_corrected"] += len(rewritten_docs)
        olds = {(o or v) for v, (o, _n, _r) in vs.items()}
        for (t,) in c.execute(
            text("select s.text" + CUR + " and d.variant='cleaned' where s.item_id=:i"), {"i": item}
        ):
            n["cleaned_old_prefixes"] += sum(
                int(t.startswith(f"{o}:")) + t.count(f"\n{o}:") for o in olds
            )
        ents = {}
        for v, (_o, new, _r) in vs.items():
            ents[v] = (
                c.execute(
                    text("select entity_id from corpus.entities where natural_id=:n"),
                    {"n": person_id(new)},
                ).scalar()
                if new
                else None
            )
        for ev, sid, voice in c.execute(
            text(
                "select e.evidence_id, e.speaker_id, s.voice_id from "
                "corpus.evidence e join corpus.segments s on "
                "s.item_id=e.item_id and s.document_id=e.document_id and "
                "s.seq=e.start_seq where e.item_id=:i and "
                "s.voice_id = any(:vs)"
            ),
            {"i": item, "vs": list(vs)},
        ):
            n["evidence_on_listed_voices"] += 1
            n["evidence_speaker_changes"] += int(sid != ents[voice])
        for iid, vt, surf, voice in c.execute(
            text(
                "select i.insight_id, i.speaker_voice_type, i.surfaceable, "
                "s.voice_id from corpus.insights i join lateral (select "
                "sp.evidence_id from corpus.insight_support sp where "
                "sp.insight_id=i.insight_id order by sp.ord limit 1) f on "
                "true join corpus.evidence e on e.evidence_id=f.evidence_id "
                "join corpus.segments s on s.item_id=e.item_id and "
                "s.document_id=e.document_id and s.seq=e.start_seq where "
                "i.item_id=:i and s.voice_id = any(:vs)"
            ),
            {"i": item, "vs": list(vs)},
        ):
            new = vs[voice][1]
            want = (
                (None, None) if new else ("commercial" if vt == "commercial" else "unknown", False)
            )
            n["insights_first_quoted_on_listed"] += 1
            n["insights_type_or_shown_change"] += int((vt, surf) != want)
        n["chunks_in_items"] += (
            c.execute(
                text("select count(*) from corpus.search_chunks where item_id=:i"), {"i": item}
            ).scalar()
            or 0
        )
        n["attribution_rows_in_items"] += (
            c.execute(
                text("select count(*) from corpus.insight_attribution where item_id=:i"),
                {"i": item},
            ).scalar()
            or 0
        )
        # Names on two voices of the episode after the change, by raw labels.
        after = defaultdict(set)
        for voice, label in c.execute(
            text(
                "select distinct s.voice_id, s.speaker_label"
                + CUR
                + " and d.variant='raw' where s.item_id=:i and s.voice_id is not null"
            ),
            {"i": item},
        ):
            name = vs[voice][1] if voice in vs else (label if label and label != voice else None)
            if name:
                after[name].add(voice)
        for name, on in after.items():
            if len(on) > 1:
                print("DUPLICATE after", item, name, sorted(on))
                n["duplicate_names_after"] += 1
for k in sorted(n):
    print(f"{k} {n[k]}")
