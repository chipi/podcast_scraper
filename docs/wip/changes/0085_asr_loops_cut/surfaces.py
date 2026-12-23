"""0085: every place in the corpus schema that could hold a segment seq, a character offset, a
document length or a word index, found by schema, not by reading. Read-only; prints names and
counts, no text.

1. Every column with a foreign key to ``corpus.documents`` or ``corpus.segments``.
2. Every column whose name looks like a seq, offset, position, length or index.
3. Every JSONB column of a table keyed by item or document, with the top-level keys (and, for
   lists of objects, the first entry's keys) seen on the 134 items' rows.

    python surfaces.py LOOPS_DIR
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, List, Optional

import ro38
from sqlalchemy import column, create_engine, select, table, text

NAME = re.compile(r"seq|offset|char_|_char|position|length|_len|index|word|span|start|end", re.I)

# pg_constraint, not information_schema: the latter shows only constraints the role owns, and
# corpus_ro owns none (it printed no key at all).
FKS = text("""
SELECT c.conrelid::regclass::text AS tbl, pg_get_constraintdef(c.oid) AS def
FROM pg_constraint c
WHERE c.contype = 'f' AND c.connamespace = 'corpus'::regnamespace
  AND c.confrelid IN ('corpus.documents'::regclass, 'corpus.segments'::regclass)
ORDER BY 1, 2""")
#: Tables whose JSONB is split by a kind column, so each kind's keys show on their own.
BY_KIND = {"item_sidecars": "kind", "enrichment_outputs": "enricher_id"}
COLS = text("""SELECT table_name, column_name, data_type FROM information_schema.columns
    WHERE table_schema = 'corpus' ORDER BY table_name, ordinal_position""")


def keys_of(value, depth=0):
    if isinstance(value, dict):
        out = set(value)
        if depth < 1:
            for v in value.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    out |= {f"[].{k}" for k in v[0]}
        return out
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return {f"[].{k}" for k in value[0]}
    if isinstance(value, list):
        return {f"list of {type(value[0]).__name__ if value else 'nothing'}"}
    return {type(value).__name__}


def jsonb_query(t: str, col: str, key: str, kind: Optional[str], ids: List[int]) -> Any:
    """The JSONB column's non-null values on the 134 items, built with Core (the table and column
    names come from the catalog, so they are quoted as identifiers, never pasted into SQL)."""
    tbl = table(t, column(col), column("item_id"), column("document_id"), schema="corpus")
    if kind:
        tbl.append_column(column(kind))
    if key == "item_id":
        cols = ([tbl.c[kind]] if kind else []) + [tbl.c[col]]
        return select(*cols).where(tbl.c.item_id.in_(ids), tbl.c[col].isnot(None))
    docs = table("documents", column("document_id"), column("item_id"), schema="corpus")
    return (
        select(tbl.c[col])
        .select_from(tbl.join(docs, docs.c.document_id == tbl.c.document_id))
        .where(docs.c.item_id.in_(ids), tbl.c[col].isnot(None))
    )


def main(loops_dir: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        print("== 1. foreign keys to documents or segments")
        fk_tables = set()
        for t, definition in c.execute(FKS):
            fk_tables.add(t)
            print(f"  {t}: {definition}")
        cols = c.execute(COLS).all()
        by_table = defaultdict(list)
        for t, col, typ in cols:
            by_table[t].append((col, typ))
        print("== 2. columns named like a seq, offset, length or index")
        for t, col, typ in cols:
            if NAME.search(col) and typ not in ("timestamp with time zone", "date"):
                print(f"  {t}.{col} ({typ})")
        print("== 3. JSONB columns on tables keyed by item or document, keys on the 134 items")
        for t, columns in sorted(by_table.items()):
            names = {col for col, _ in columns}
            key = (
                "item_id"
                if "item_id" in names
                else ("document_id" if "document_id" in names else None)
            )
            if key is None:
                continue
            for col, typ in columns:
                if typ != "jsonb":
                    continue
                kind = BY_KIND.get(t)
                q = jsonb_query(t, col, key, kind, ids)
                seen: dict = defaultdict(set)
                n: dict = defaultdict(int)
                for row in c.execute(q):
                    k = row[0] if kind else "-"
                    n[k] += 1
                    seen[k] |= keys_of(row[-1])
                for k in sorted(seen):
                    label = f"{t}.{col}" + (f" [{kind}={k}]" if kind else "")
                    print(f"  {label}: {n[k]} row(s) on the 134; keys {sorted(seen[k])}")
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
