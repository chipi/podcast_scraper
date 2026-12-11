"""0072's insight_attribution change by the attribution rule itself (``db.graph.first_speakers``:
the first current supporting quote, by ``ord`` then evidence id, whose speaker is a person whose
canonical's shown label is not raw), with each quote's speaker as 0072 leaves it: a quote whose
first segment is one of the 52 voices takes the entity at ``person_id(new name)``, or none when
the voice is unnamed. The predictor's own count looked at the first quote only.
Read only. Usage: attribution_after.py DB_URL LIST_JSON PENDING_VERDICTS_TSV"""

import json
import sys
from collections import Counter
from typing import Any

from sqlalchemy import and_, create_engine, select, text

from podcast_scraper.db.graph import _shown_label_of, raw_speaker_label
from podcast_scraper.db.schema import entities
from podcast_scraper.identity.slugify import person_id

db_url, list_path, pending_path = sys.argv[1:4]
rows = {(r[0], r[1]): r for r in json.load(open(list_path))["voices"]}
pending = [tuple(line.split("\t")[:2]) for line in list(open(pending_path))[1:]]

C: Counter[str] = Counter()
with create_engine(db_url).connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    item_of = {}
    override = {}
    for ep, voice in pending:
        new = rows[(ep, voice)][4]
        want = None
        if new:
            want = conn.execute(
                text("select entity_id from corpus.entities where natural_id=:n"),
                {"n": person_id(new)},
            ).scalar()
        item = conn.execute(
            text("select item_id from corpus.content_items where natural_id=:e and served=1"),
            {"e": ep},
        ).scalar()
        item_of[ep] = item
        for (eid,) in conn.execute(
            text(
                "select e.evidence_id from corpus.evidence e join corpus.segments s"
                " on s.document_id=e.document_id and s.seq=e.start_seq"
                " where e.item_id=:i and s.voice_id=:v"
            ),
            {"i": item, "v": voice},
        ):
            override[eid] = want
    items: list[Any] = sorted(set(v for v in item_of.values() if v is not None))
    quotes = conn.execute(
        text(
            "select sp.insight_id, sp.ord, e.evidence_id, e.speaker_id from corpus.insights i"
            " join corpus.insight_support sp on sp.insight_id=i.insight_id"
            " join corpus.evidence e on e.evidence_id=sp.evidence_id"
            " where i.item_id = any(:items) and not exists (select 1 from corpus.documents d"
            "   where d.item_id=e.item_id and d.supersedes_id=e.document_id)"
            " order by sp.insight_id, sp.ord, e.evidence_id"
        ),
        {"items": items},
    ).all()
    speakers = {q.speaker_id for q in quotes} | set(override.values())
    speakers.discard(None)
    sp, k = entities.alias("sp"), entities.alias("k")
    shown = _shown_label_of(k)
    named = dict(
        conn.execute(
            select(sp.c.entity_id, k.c.entity_id)
            .select_from(sp.join(k, k.c.entity_id == sp.c.canonical_id))
            .where(
                and_(
                    sp.c.entity_id.in_(sorted(speakers)),
                    sp.c.type == "person",
                    shown.is_not(None),
                    ~raw_speaker_label(shown),
                )
            )
        ).all()
    )
    stored: dict[Any, Any] = dict(
        conn.execute(
            text(
                "select insight_id, person_id from corpus.insight_attribution"
                " where item_id = any(:items)"
            ),
            {"items": items},
        ).all()
    )
    insight_ids = [
        r[0]
        for r in conn.execute(
            text("select insight_id from corpus.insights where item_id = any(:items)"),
            {"items": items},
        )
    ]
    by_insight: dict[Any, list[Any]] = {}
    for q in quotes:
        by_insight.setdefault(q.insight_id, []).append(q)

    def first(qs, after):
        for q in qs:
            s = override.get(q.evidence_id, q.speaker_id) if after else q.speaker_id
            if s in named:
                return named[s]
        return None

    for iid in insight_ids:
        qs = by_insight.get(iid, [])
        before, after = first(qs, False), first(qs, True)
        C["insights of the 46 items"] += 1
        C["rule before equals stored attribution"] += before == stored.get(iid)
        if before != after:
            kind = "removed" if after is None else "added" if before is None else "changed"
            C[f"insight_attribution: {kind}"] += 1
            if after is not None and qs and override.get(qs[0].evidence_id, "x") is None:
                C["of which kept on a later named quote (first quote's voice unnamed)"] += 1
    conn.rollback()
print("evidence speaker overrides", len(override))
for k_, n in sorted(C.items()):
    print(f"{n:>8}  {k_}")
