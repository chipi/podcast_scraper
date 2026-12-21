"""The stale speakers 0072 takes off (m0025's rule on rows: a person with a host or guest role on
the item, labelled as one of the 52 voices' old names, on no raw voice's label after), and what
else each holds on the item: its item_entities edges, item_nodes row, insight_mentions rows.
Read only. Usage: stale_speakers.py DB_URL LIST_JSON PENDING_VERDICTS_TSV"""

import json
import sys
from collections import defaultdict
from typing import Any, DefaultDict

from sqlalchemy import create_engine, text

from podcast_scraper.identity.slugify import person_id

db_url, list_path, pending_path = sys.argv[1:4]
rows = {(r[0], r[1]): r for r in json.load(open(list_path))["voices"]}
pending: DefaultDict[str, dict[str, Any]] = defaultdict(dict)
for line in list(open(pending_path))[1:]:
    ep, voice = line.split("\t")[:2]
    pending[ep][voice] = rows[(ep, voice)]

with create_engine(db_url).connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    q = lambda sql, **kw: conn.execute(text(sql), kw).all()  # noqa: E731
    for ep, voices in sorted(pending.items()):
        item = q("select item_id from corpus.content_items where natural_id=:e and served=1", e=ep)[
            0
        ][0]
        after = {
            r[0]
            for r in q(
                "select distinct s.speaker_label from corpus.documents d join"
                " corpus.segments s on s.document_id=d.document_id where"
                " d.item_id=:i and d.variant='raw' and d.supersedes_id is null and"
                " s.speaker_label is not null and s.voice_id <> all(:vs)",
                i=item,
                vs=list(voices),
            )
        } | {r[4] for r in voices.values() if r[4]}
        on_voice = set()
        for lab in after:
            try:
                on_voice.add(person_id(lab))
            except ValueError:
                pass
        olds = {r[2] for r in voices.values() if r[2]}
        for pid, nat, lab, role in q(
            "select pr.person_id, e.natural_id, e.label, pr.role from corpus.person_roles pr"
            " join corpus.entities e on e.entity_id=pr.person_id where pr.item_id=:i"
            " and pr.role in ('host','guest')",
            i=item,
        ):
            if lab in olds and person_id(lab) not in on_voice and nat not in on_voice:
                edges = q(
                    "select role, edge_props::text from corpus.item_entities"
                    " where item_id=:i and entity_id=:p order by role",
                    i=item,
                    p=pid,
                )
                node = q(
                    "select position from corpus.item_nodes where item_id=:i and entity_id=:p",
                    i=item,
                    p=pid,
                )
                mentions = q(
                    "select count(*) from corpus.insight_mentions m join corpus.insights n"
                    " on n.insight_id=m.insight_id where n.item_id=:i and m.entity_id=:p",
                    i=item,
                    p=pid,
                )[0][0]
                renamed = [r[4] for r in voices.values() if r[2] == lab and r[4]]
                print(
                    f"{ep[:8]}\t{lab}\trole={role}\tedges={[tuple(e) for e in edges]}"
                    f"\tnode={bool(node)}\tinsight_mentions={mentions}\trenamed_to={renamed}"
                )
    conn.rollback()
