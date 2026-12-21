"""For the 15 respellings: is the stored label the published identity build's display name of the
entity person_id(listed name), or of its canonical? Read only."""

import sys

from sqlalchemy import create_engine, text

from podcast_scraper.identity.slugify import person_id

rows = [line.split(" | ") for line in open(sys.argv[2]) if line.startswith("other")]
with create_engine(sys.argv[1]).connect() as c:
    c.execute(text("SET TRANSACTION READ ONLY"))
    b = c.execute(text("select max(build_id) from corpus.identity_builds")).scalar()
    for _, ep, voice, _, listed, stored, _ in rows:
        nid = person_id(listed)
        r = c.execute(
            text(
                "select e.entity_id, e.label, e.canonical_id, ce.label,"
                " ic.display_name from corpus.entities e"
                " join corpus.entities ce on ce.entity_id=e.canonical_id"
                " left join corpus.identity_members m on m.member_id=e.entity_id"
                " and m.build_id=:b"
                " left join corpus.identity_clusters ic on"
                " ic.build_id=m.build_id and ic.cluster_id=m.cluster_id"
                " and ic.scope=m.scope where e.natural_id=:n"
            ),
            {"n": nid, "b": b},
        ).first()
        verdict = (
            "no entity"
            if r is None
            else (
                "display==stored"
                if r[4] == stored
                else ("canonical label==stored" if r[3] == stored else "MISMATCH")
            )
        )
        print(f"{listed:>16} -> {stored:<16} {nid:<28} {verdict}  {r}")
    c.rollback()
