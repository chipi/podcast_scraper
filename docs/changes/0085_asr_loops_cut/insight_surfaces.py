"""0085: every row that depends on the 2 deleted insights and the 7 deleted evidence rows. Lists
each foreign key to ``insights`` and ``evidence`` (``pg_constraint``) with its row count for the
deleted ids, then the tables that name an insight by text id with no foreign key (``embeddings``
``object_id``, ``nli_scores`` ``insight_a``/``insight_b``), matched on the insight's id and its
``natural_id``. Also the cluster and canonical rows a delete would lower. Read-only; ids and
counts only.

    python insight_surfaces.py
"""

import ro38
from sqlalchemy import column, create_engine, func, or_, select, table, text

INSIGHTS = [147669, 113090]
EVIDENCE = [130326, 152009, 221456, 221458, 221483, 240689, 288188]
FKS = text("""SELECT c.conrelid::regclass::text AS tbl, a.attname AS col,
        c.confrelid::regclass::text AS ref, c.confdeltype AS on_delete
    FROM pg_constraint c
    JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey)
    WHERE c.contype = 'f' AND c.confrelid IN ('corpus.insights'::regclass,
        'corpus.evidence'::regclass)
    ORDER BY 1, 2""")


def _count(c, tbl: str, col: str, ids) -> int:
    schema, _, name = tbl.rpartition(".")
    t = table(name, column(col), schema=schema or "corpus")
    return int(c.execute(select(func.count()).select_from(t).where(t.c[col].in_(ids))).scalar_one())


def main() -> None:
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        print("foreign keys to insights and evidence, rows on the deleted ids:")
        for r in c.execute(FKS):
            ids = INSIGHTS if r.ref.endswith("insights") else EVIDENCE
            n = _count(c, r.tbl, r.col, ids)
            print(f"  {r.tbl}.{r.col} -> {r.ref} (on delete {r.on_delete}): {n}")
        natural = [
            n
            for (n,) in c.execute(
                text("SELECT natural_id FROM corpus.insights WHERE insight_id = ANY(:i)"),
                {"i": INSIGHTS},
            )
        ]
        names = [str(i) for i in INSIGHTS] + natural
        print("insight natural ids found:", len(natural))
        emb = table("embeddings", column("kind"), column("object_id"), schema="corpus")
        for kind, n in c.execute(
            select(emb.c.kind, func.count()).where(emb.c.object_id.in_(names)).group_by(emb.c.kind)
        ):
            print(f"  embeddings kind {kind}: {n}")
        quotes = [
            n
            for (n,) in c.execute(
                text("SELECT natural_id FROM corpus.evidence WHERE evidence_id = ANY(:e)"),
                {"e": EVIDENCE},
            )
        ]
        print("evidence natural ids found:", len(quotes))
        n = c.execute(
            select(func.count())
            .select_from(emb)
            .where(emb.c.kind == "quote", emb.c.object_id.in_(quotes))
        ).scalar_one()
        print(f"  embeddings kind quote on the deleted evidence: {n}")
        nli = table("nli_scores", column("insight_a"), column("insight_b"), schema="corpus")
        n = c.execute(
            select(func.count())
            .select_from(nli)
            .where(or_(nli.c.insight_a.in_(names), nli.c.insight_b.in_(names)))
        ).scalar_one()
        print(f"  nli_scores rows naming either: {n}")
        lowered = c.execute(
            text(
                "SELECT count(DISTINCT (build_id, cluster_id)) FROM corpus.cluster_members"
                " WHERE insight_id = ANY(:i)"
            ),
            {"i": INSIGHTS},
        ).scalar_one()
        print(f"  clusters whose member_count a delete lowers: {lowered}")
        reps = c.execute(
            text(
                "SELECT count(*) FROM corpus.canonical_insights"
                " WHERE representative_insight_id = ANY(:i)"
            ),
            {"i": INSIGHTS},
        ).scalar_one()
        print(f"  canonical_insights with either as representative: {reps}")
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main()
