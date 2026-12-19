"""0084's step 7 on a TEMPLATE copy of c_rc_walk (rows migrations to 0081 applied).

Usage: measure_0084.py main|undo DB_URL OUT_DIR. Prints counts, shas and ids only, never
transcript text (a refusal message names items and shas, not text).

``main`` (c_m0084), in order: the before-state (digests, §4's counts, ``check-corpus``), the gate
report, the apply, the after-state against §4's predictions, the receipts' shape, a second apply.

``undo`` (c_m0084_u), in order: the negative controls of §4 (b), (c) and (g), each breaking one
thing in the rows, running the apply, and putting the thing back; then apply, undo (every restored
row against its receipt, the state against the before-state), and apply again.

Digests are an order-free sum of ``hashtextextended`` over each row's text form, per scope.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

from sqlalchemy import (
    and_,
    cast,
    column,
    create_engine,
    func,
    literal_column,
    Numeric,
    select,
    table as sql_table,
    Text,
    text,
)
from sqlalchemy.engine import Connection, Engine

from podcast_scraper.db import corpus_checks
from podcast_scraper.db.schema import documents
from podcast_scraper.upgrade import rows
from podcast_scraper.upgrade.migrations import m0084_cleaned_documents_deleted as m

MODE, URL, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
NATURALS = sorted(m.EXPECTED)
UNLISTED = ["38c1d164-cc01-11f1-b260-1f602f3533d5", "substack:post:174609513"]
MID = m.MIGRATION_ID


def q(conn: Connection, sql: str, **params: Any) -> Any:
    return conn.execute(text(sql), params).all()


def one(conn: Connection, sql: str, **params: Any) -> Any:
    return conn.execute(text(sql), params).scalar_one()


def digest(conn: Connection, table: str, where: str, **params: Any) -> str:
    """``count:sum`` of ``hashtextextended`` over the text form of each row of ``table``."""
    row = sql_table(table, schema="corpus").alias("t")
    hashed = cast(func.hashtextextended(cast(literal_column("t"), Text), 0), Numeric)
    stmt = select(func.count(), func.coalesce(func.sum(hashed), 0)).select_from(row)
    found = conn.execute(stmt.where(text(where)), params).one()
    return f"{found[0]}:{found[1]}"


def state(engine: Engine) -> Dict[str, Any]:
    """Digests of what the delete must and must not touch."""
    with engine.connect() as conn:
        ids = [
            int(r[0])
            for r in q(
                conn,
                "SELECT item_id FROM corpus.content_items WHERE natural_id = ANY(:n)",
                n=NATURALS,
            )
        ]
        kept = (
            "item_id = ANY(:i) AND NOT (kind = 'transcript' AND variant = 'cleaned')"  # documents
        )
        out: Dict[str, Any] = {"items": len(ids)}
        out["documents_cleaned_of_36"] = digest(
            conn,
            "documents",
            "item_id = ANY(:i) AND kind = 'transcript' AND variant = 'cleaned'",
            i=ids,
        )
        out["documents_kept_of_36"] = digest(conn, "documents", kept, i=ids)
        out["segments_kept_of_36"] = digest(
            conn,
            "segments",
            "item_id = ANY(:i) AND document_id IN (SELECT document_id FROM corpus.documents "
            "WHERE item_id = ANY(:i) AND NOT (kind = 'transcript' AND variant = 'cleaned'))",
            i=ids,
        )
        out["segments_cleaned_of_36"] = digest(
            conn,
            "segments",
            "item_id = ANY(:i) AND document_id IN (SELECT document_id FROM corpus.documents "
            "WHERE item_id = ANY(:i) AND kind = 'transcript' AND variant = 'cleaned')",
            i=ids,
        )
        out["content_items_36"] = digest(conn, "content_items", "item_id = ANY(:i)", i=ids)
        out["content_items_other"] = digest(conn, "content_items", "NOT (item_id = ANY(:i))", i=ids)
        out["documents_other"] = digest(conn, "documents", "NOT (item_id = ANY(:i))", i=ids)
        out["segments_other"] = digest(conn, "segments", "NOT (item_id = ANY(:i))", i=ids)
        for table in ("search_chunks", "evidence", "insights", "item_sidecars"):
            out[table] = digest(conn, table, "true")
        out["embeddings"] = digest(conn, "embeddings", "true")
        out["unlisted"] = [
            list(r)
            for r in q(
                conn,
                "SELECT ci.natural_id, d.document_id, d.version, ci.updated_at::text, "
                "(SELECT count(*) FROM corpus.segments s WHERE s.item_id = d.item_id "
                "AND s.document_id = d.document_id) FROM corpus.content_items ci "
                "JOIN corpus.documents d ON d.item_id = ci.item_id AND d.kind = 'transcript' "
                "AND d.variant = 'cleaned' WHERE ci.natural_id = ANY(:n) ORDER BY 1",
                n=UNLISTED,
            )
        ]
        out["revision"] = one(conn, "SELECT revision FROM corpus.corpus_revision")
        out["status"] = conn.execute(
            text("SELECT status FROM corpus.corpus_migrations WHERE natural_id = :n"), {"n": MID}
        ).scalar_one_or_none()
        out["receipts_0084"] = one(
            conn,
            "SELECT count(*) FROM corpus.migration_receipts r JOIN corpus.corpus_migrations c "
            "ON c.migration_id = r.migration_id WHERE c.natural_id = :n",
            n=MID,
        )
        return out


def keyed_to_cleaned(conn: Connection, name: str) -> int:
    """Rows of table ``name`` keyed to a cleaned transcript document."""
    x = sql_table(name, column("item_id"), column("document_id"), schema="corpus")
    on = and_(documents.c.item_id == x.c.item_id, documents.c.document_id == x.c.document_id)
    return conn.execute(
        select(func.count())
        .select_from(x.join(documents, on))
        .where(documents.c.kind == "transcript", documents.c.variant == "cleaned")
    ).scalar_one()


def counts(engine: Engine) -> Dict[str, Any]:
    """§4's integers."""
    with engine.connect() as conn:
        o: Dict[str, Any] = {}
        o["cleaned_transcript_documents"] = one(
            conn,
            "SELECT count(*) FROM corpus.documents "
            "WHERE kind = 'transcript' AND variant = 'cleaned'",
        )
        o["cleaned_transcript_segments"] = one(
            conn,
            "SELECT count(*) FROM corpus.segments s JOIN corpus.documents d "
            "ON d.item_id = s.item_id AND d.document_id = s.document_id "
            "WHERE d.kind = 'transcript' AND d.variant = 'cleaned'",
        )
        o["cleaned_article_documents"] = one(
            conn,
            "SELECT count(*) FROM corpus.documents WHERE kind = 'article' AND variant = 'cleaned'",
        )
        o["cleaned_article_segments"] = one(
            conn,
            "SELECT count(*) FROM corpus.segments s JOIN corpus.documents d "
            "ON d.item_id = s.item_id AND d.document_id = s.document_id "
            "WHERE d.kind = 'article' AND d.variant = 'cleaned'",
        )
        o["items_with_cleaned_transcript"] = one(
            conn,
            "SELECT count(DISTINCT item_id) FROM corpus.documents "
            "WHERE kind = 'transcript' AND variant = 'cleaned'",
        )
        o["raw_adfree_docs_of_36"] = [
            list(r)
            for r in q(
                conn,
                "SELECT d.variant, count(DISTINCT d.document_id), count(s.seq) "
                "FROM corpus.documents d JOIN corpus.content_items i ON i.item_id = d.item_id "
                "LEFT JOIN corpus.segments s ON s.item_id = d.item_id "
                "AND s.document_id = d.document_id "
                "WHERE i.natural_id = ANY(:n) AND d.kind = 'transcript' "
                "AND d.variant IN ('raw', 'adfree') "
                "GROUP BY 1 ORDER BY 1",
                n=NATURALS,
            )
        ]
        o["flags_of_36"] = [
            int(x)
            for x in q(
                conn,
                "SELECT count(*), count(*) FILTER (WHERE has_transcript), "
                "count(*) FILTER (WHERE served = 1), count(*) FILTER (WHERE withheld), "
                "count(*) FILTER (WHERE unusable) FROM corpus.content_items "
                "WHERE natural_id = ANY(:n)",
                n=NATURALS,
            )[0]
        ]
        for table in ("content_items", "search_chunks", "evidence", "insights", "embeddings"):
            o[table] = conn.execute(
                select(func.count()).select_from(sql_table(table, schema="corpus"))
            ).scalar_one()
        o["newest_served_podcast_updated_at"] = one(
            conn,
            "SELECT max(updated_at)::text FROM corpus.content_items "
            "WHERE content_type = 'podcast_episode' AND served = 1",
        )
        o["keyed_to_a_cleaned_transcript"] = {
            t: keyed_to_cleaned(conn, t)
            for t in (
                "evidence",
                "insights",
                "search_chunks",
                "podcast_ad_maps",
                "podcast_word_timings",
            )
        }
        return o


def check_corpus(engine: Engine) -> Dict[str, int]:
    with engine.connect() as conn:
        results = corpus_checks.run_checks(conn, corpus_checks.CHECKS)
    return {r.name: r.count for r in results}


def receipts_shape(engine: Engine) -> Dict[str, Any]:
    with engine.connect() as conn:
        by_table = dict(
            (r[0], int(r[1]))
            for r in q(
                conn,
                "SELECT r.target_table, count(*) FROM corpus.migration_receipts r "
                "JOIN corpus.corpus_migrations c ON c.migration_id = r.migration_id "
                "WHERE c.natural_id = :n GROUP BY 1",
                n=MID,
            )
        )
        per_item = q(
            conn,
            "SELECT r.before->>'item_id' AS it, count(*) AS n, "
            "max(r.seq) FILTER (WHERE r.target_table = 'segments') AS last_segment, "
            "min(r.seq) FILTER (WHERE r.target_table = 'documents') AS the_document, "
            "count(*) FILTER (WHERE r.target_table = 'segments') AS segs, "
            "count(*) FILTER (WHERE r.target_table = 'documents') AS docs "
            "FROM corpus.migration_receipts r JOIN corpus.corpus_migrations c "
            "ON c.migration_id = r.migration_id WHERE c.natural_id = :n GROUP BY 1",
            n=MID,
        )
        names = dict(
            (str(r[0]), r[1])
            for r in q(
                conn,
                "SELECT item_id, natural_id FROM corpus.content_items WHERE natural_id = ANY(:n)",
                n=NATURALS,
            )
        )
        return {
            "by_table": by_table,
            "items_with_receipts": len(per_item),
            "per_item_equals_segments_plus_one": all(
                r.n == m.EXPECTED[names[r.it]].segments + 1 for r in per_item
            ),
            "segments_before_document_in_seq": all(
                r.last_segment < r.the_document for r in per_item
            ),
            "one_document_receipt_per_item": all(r.docs == 1 for r in per_item),
            "receipt_text_bytes": one(
                conn,
                "SELECT coalesce(sum(octet_length(r.before->>'text')), 0) "
                "FROM corpus.migration_receipts r "
                "JOIN corpus.corpus_migrations c ON c.migration_id = r.migration_id "
                "WHERE c.natural_id = :n AND r.target_table = 'segments'",
                n=MID,
            ),
            "sample": {
                "6e09d5ae": next(
                    (
                        r.n
                        for r in per_item
                        if names.get(r.it) == "6e09d5ae-4028-499d-9606-734aadb982d4"
                    ),
                    None,
                ),
                "aebd96be": next(
                    (
                        r.n
                        for r in per_item
                        if names.get(r.it) == "aebd96be-c44a-11f1-80a0-ef65a15b8484"
                    ),
                    None,
                ),
            },
        }


#: Per table, a receipt's before-image against the row now in the table: receipts, rows present,
#: rows whose jsonb text hashes to the before-image's.
RESTORED = {
    "segments": text(
        "SELECT count(*), count(s.*), count(*) FILTER (WHERE s.*::text IS NOT NULL AND "
        "encode(sha256(convert_to(to_jsonb(s)::text, 'UTF8')), 'hex') = "
        "encode(sha256(convert_to(r.before::text, 'UTF8')), 'hex')) "
        "FROM corpus.migration_receipts r JOIN corpus.corpus_migrations c "
        "ON c.migration_id = r.migration_id AND c.natural_id = :n "
        "LEFT JOIN corpus.segments s ON (s.item_id, s.document_id, s.seq) = "
        "((r.before->>'item_id')::bigint, (r.before->>'document_id')::bigint, "
        "(r.before->>'seq')::int) "
        "WHERE r.target_table = 'segments'"
    ),
    "documents": text(
        "SELECT count(*), count(s.*), count(*) FILTER (WHERE s.*::text IS NOT NULL AND "
        "encode(sha256(convert_to(to_jsonb(s)::text, 'UTF8')), 'hex') = "
        "encode(sha256(convert_to(r.before::text, 'UTF8')), 'hex')) "
        "FROM corpus.migration_receipts r JOIN corpus.corpus_migrations c "
        "ON c.migration_id = r.migration_id AND c.natural_id = :n "
        "LEFT JOIN corpus.documents s ON s.document_id = (r.before->>'document_id')::bigint "
        "WHERE r.target_table = 'documents'"
    ),
}


def restored_equal_to_receipts(engine: Engine) -> Dict[str, Any]:
    """After an undo: each receipt's before-image against the row now in the table, by sha256 of
    the row's jsonb text (a delete's before-image is the whole row)."""
    with engine.connect() as conn:
        out: Dict[str, Any] = {}
        for table, statement in RESTORED.items():
            row = conn.execute(statement, {"n": MID}).one()
            out[table] = {"receipts": row[0], "rows_present": row[1], "sha_equal": row[2]}
        return out


def step(sql: str, params: Dict[str, Any]) -> Callable[[Connection], None]:
    """One statement with its parameters, as a step of ``control`` (the result is dropped)."""

    def run(conn: Connection) -> None:
        conn.execute(text(sql), params)

    return run


def step_all(statements: List[Any]) -> Callable[[Connection], None]:
    """Several ``(sql, params)`` statements, run in order, as one step of ``control``."""

    def run(conn: Connection) -> None:
        for sql, params in statements:
            conn.execute(text(sql), params)

    return run


def stamp(label: str, t0: float) -> None:
    print(f"== {label} ({time.time() - t0:.0f} s)", flush=True)


def migration(**attrs: Any) -> m.CleanedDocumentsDeletedMigration:
    made = m.CleanedDocumentsDeletedMigration()
    for k, v in attrs.items():
        setattr(made, k, v)
    return made


def refused(engine: Engine, mig: m.CleanedDocumentsDeletedMigration) -> str:
    try:
        rows.run_migration(engine, mig, options={})
    except rows.RowsRefused as exc:
        return f"refused: {str(exc)[:260]}"
    except Exception as exc:
        return f"ERROR {type(exc).__name__}: {str(exc)[:200]}"
    return "APPLIED (unexpected)"


# The database container's /dev/shm is too small for a parallel worker's segment (DiskFull on
# check-corpus' attribution query), so every statement here runs without parallel workers.
engine = create_engine(URL, connect_args={"options": "-c max_parallel_workers_per_gather=0"})
report: Dict[str, Any] = {}
t0 = time.time()

if MODE == "main":
    s0, c0, k0 = state(engine), counts(engine), check_corpus(engine)
    report["before"], report["counts_before"], report["check_corpus_before"] = s0, c0, k0
    stamp("before " + json.dumps({k: v for k, v in c0.items() if k != "x"}, default=str), t0)
    stamp("check-corpus before: failing " + json.dumps({k: v for k, v in k0.items() if v}), t0)
    gate = rows.gate_report(
        engine, migration(), snapshot="c_rc_walk (rows migrations to 0081)", options={}
    )
    gate.pop("plan_inputs", None)
    (OUT / "0084.gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True, default=str, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report["gate"] = {
        k: gate.get(k) for k in ("computed_class", "why", "rows_changed_by_table", "verify")
    }
    stamp("gate " + json.dumps(report["gate"], default=str), t0)
    report["gate_left_state_unchanged"] = state(engine) == s0
    print("gate left state unchanged:", report["gate_left_state_unchanged"], flush=True)

    dry = rows.run_migration(engine, migration(), dry_run=True, options={})
    report["dry_run"] = {k: dry.result.get(k) for k in ("counts", "receipts_by_table", "verify")}
    report["dry_run_left_state_unchanged"] = state(engine) == s0
    stamp("dry run " + json.dumps(report["dry_run"], default=str), t0)

    out = rows.run_migration(engine, migration(), options={})
    res = out.result
    report["apply"] = {
        k: res.get(k) for k in ("counts", "receipts_by_table", "receipts", "verify", "message")
    }
    stamp("apply " + json.dumps(report["apply"], default=str), t0)
    s1, c1, k1 = state(engine), counts(engine), check_corpus(engine)
    report["after"], report["counts_after"], report["check_corpus_after"] = s1, c1, k1
    report["receipts_shape"] = receipts_shape(engine)
    print("after counts:", json.dumps(c1, default=str), flush=True)
    print("receipts shape:", json.dumps(report["receipts_shape"], default=str), flush=True)
    must_equal = [
        "documents_kept_of_36", "segments_kept_of_36", "content_items_36", "content_items_other",
        "documents_other", "segments_other", "search_chunks", "evidence", "insights",
        "item_sidecars", "embeddings", "unlisted",
    ]  # fmt: skip
    report["unmoved"] = {k: s1[k] == s0[k] for k in must_equal}
    report["moved"] = {
        k: [s0[k], s1[k]] for k in ("documents_cleaned_of_36", "segments_cleaned_of_36")
    }
    report["revision"] = [s0["revision"], s1["revision"]]
    print("unmoved:", json.dumps(report["unmoved"]), flush=True)
    print("moved:", json.dumps(report["moved"]), "revision", report["revision"], flush=True)
    report["check_corpus_equal"] = k0 == k1
    print(
        "check-corpus before == after:",
        report["check_corpus_equal"],
        "failing after:",
        {k: v for k, v in k1.items() if v},
        flush=True,
    )
    report["second_apply"] = refused(engine, migration())
    print("second apply:", report["second_apply"], flush=True)
    report["receipts_after_second"] = state(engine)["receipts_0084"]
    report["revision_after_second"] = state(engine)["revision"]

elif MODE == "undo":
    s0 = state(engine)
    report["before"] = s0
    base = json.loads(m.LIST_FILE.read_text(encoding="utf-8"))
    entries: List[Dict[str, str]] = base["entries"]
    first = entries[0]["item"]

    def listfile(name: str, new_entries: List[Dict[str, str]]) -> Path:
        path = OUT / name
        path.write_text(json.dumps({"migration": MID, "entries": new_entries}), encoding="utf-8")
        return path

    def cleaned_doc(conn: Connection, natural: str) -> Any:
        return q(
            conn,
            "SELECT d.item_id, d.document_id, d.body_sha256 FROM corpus.documents d "
            "JOIN corpus.content_items i ON i.item_id = d.item_id "
            "WHERE i.natural_id = :n AND d.kind = 'transcript' AND d.variant = 'cleaned'",
            n=natural,
        )[0]

    controls: Dict[str, str] = {}

    def control(
        name: str,
        brk: Callable[[Connection], None],
        undo: Callable[[Connection], None],
        **attrs: Any,
    ) -> None:
        before = state(engine)
        with engine.begin() as conn:
            brk(conn)
        try:
            said = refused(engine, migration(**attrs))
        finally:
            with engine.begin() as conn:
                undo(conn)
        after = state(engine)
        same = {k: v for k, v in after.items() if k not in ("revision",)} == {
            k: v for k, v in before.items() if k not in ("revision",)
        }
        controls[name] = (
            f"{said} | receipts {after['receipts_0084']}, "
            f"revision {before['revision']}->{after['revision']}, rows restored equal: {same}"
        )
        print(f"control {name}: {controls[name]}", flush=True)

    with engine.connect() as conn:
        item, doc, sha = cleaned_doc(conn, first)
        seq0_text = one(
            conn,
            "SELECT text FROM corpus.segments WHERE item_id = :i AND document_id = :d AND seq = 0",
            i=item,
            d=doc,
        )
        entity = one(conn, "SELECT min(entity_id) FROM corpus.entities")
    key = {"i": item, "d": doc}
    ev = (
        "INSERT INTO corpus.evidence (natural_id, item_id, document_id, start_seq, start_offset, "
        "end_seq, end_offset, text) VALUES ('ctl:ev', :i, :d, 0, 0, 0, 1, 'x')"
    )
    insights = (
        "INSERT INTO corpus.insights (natural_id, item_id, document_id, insight_type, rank, "
        "routing_tag, grounded, text_origin, text) VALUES "
        "('ctl:in', :i, :d, 'claim', 0, 'surface', false, 'authored', 'x')"
    )
    chunks = (
        "INSERT INTO corpus.search_chunks (natural_id, item_id, document_id, start_seq, "
        "start_offset, end_seq, end_offset) VALUES ('ctl:ch', :i, :d, 0, 0, 0, 1)"
    )
    admap = "INSERT INTO corpus.podcast_ad_maps (item_id, document_id, body) VALUES (:i, :d, '{}')"
    words = (
        "INSERT INTO corpus.podcast_word_timings (item_id, document_id, words) "
        "VALUES (:i, :d, '[]')"
    )
    removal = {
        "evidence": "DELETE FROM corpus.evidence WHERE item_id = :i AND document_id = :d",
        "insights": "DELETE FROM corpus.insights WHERE item_id = :i AND document_id = :d",
        "search_chunks": "DELETE FROM corpus.search_chunks WHERE item_id = :i AND document_id = :d",
        "podcast_ad_maps": (
            "DELETE FROM corpus.podcast_ad_maps WHERE item_id = :i AND document_id = :d"
        ),
        "podcast_word_timings": (
            "DELETE FROM corpus.podcast_word_timings WHERE item_id = :i AND document_id = :d"
        ),
    }
    for name, sql, table in (
        ("b evidence", ev, "evidence"),
        ("b insights", insights, "insights"),
        ("b search_chunks", chunks, "search_chunks"),
        ("b podcast_ad_maps", admap, "podcast_ad_maps"),
        ("b podcast_word_timings", words, "podcast_word_timings"),
    ):
        control(name, step(sql, key), step(removal[table], key))
    # (b) a transcript embedding of a chunk on the document: the chunk row it hangs on is the one
    # the search_chunks rule reads (embeddings has no key to documents), so both are inserted.
    control(
        "b transcript embeddings (and the chunk it hangs on)",
        step_all(
            [
                (chunks, key),
                (
                    "INSERT INTO corpus.embeddings "
                    "(kind, object_id, model, text_hash, dims, vector) "
                    "VALUES ('transcript', 'ctl:ch', 'ctl', 'ctl', 1, ARRAY[0.0])",
                    {},
                ),
            ]
        ),
        step_all(
            [
                (
                    "DELETE FROM corpus.embeddings "
                    "WHERE kind = 'transcript' AND object_id = 'ctl:ch'",
                    {},
                ),
                (removal["search_chunks"], key),
            ]
        ),
    )
    # (g) a listed item with no adfree transcript document: its adfree document is set to variant
    # 'en' (free for the item), and set back.
    control(
        "g a listed item without an adfree document",
        step(
            "UPDATE corpus.documents SET variant = 'en' "
            "WHERE item_id = :i AND kind = 'transcript' AND variant = 'adfree'",
            {"i": item},
        ),
        step(
            "UPDATE corpus.documents SET variant = 'adfree' "
            "WHERE item_id = :i AND kind = 'transcript' AND variant = 'en'",
            {"i": item},
        ),
    )
    # (c) the list
    removed = listfile("c_removed.json", entries[1:])
    control("c entry removed", step("SELECT 1", {}), step("SELECT 1", {}), list_file=removed)
    with engine.connect() as conn:
        extra_item, extra_doc, extra_sha = cleaned_doc(conn, UNLISTED[0])
    extra = listfile("c_extra.json", entries + [{"item": UNLISTED[0], "sha256": extra_sha}])
    control(
        "c 37th entry (an unlisted item)",
        step("SELECT 1", {}),
        step("SELECT 1", {}),
        list_file=extra,
    )
    flipped = [dict(e) for e in entries]
    flipped[0]["sha256"] = flipped[0]["sha256"][:-1] + (
        "0" if flipped[0]["sha256"][-1] != "0" else "1"
    )
    control(
        "c one sha changed by one character",
        step("SELECT 1", {}),
        step("SELECT 1", {}),
        list_file=listfile("c_sha.json", flipped),
    )
    repeated = listfile("c_twice.json", entries + [entries[0]])
    try:
        m.parse_list(repeated.read_bytes())
        controls["c entry repeated"] = "NOT refused (unexpected)"
    except rows.RowsRefused as exc:
        controls["c entry repeated"] = f"refused by the parser: {exc}"
    print("control c entry repeated:", controls["c entry repeated"], flush=True)
    # (g)
    control(
        "g segment text edited (stored sha equal, recomputed not)",
        step(
            "UPDATE corpus.segments SET text = text || 'x' "
            "WHERE item_id = :i AND document_id = :d AND seq = 0",
            key,
        ),
        step(
            "UPDATE corpus.segments SET text = :t "
            "WHERE item_id = :i AND document_id = :d AND seq = 0",
            {**key, "t": seq0_text},
        ),
    )
    control(
        "g a segment given a speaker_id",
        step(
            "UPDATE corpus.segments SET speaker_id = :e "
            "WHERE item_id = :i AND document_id = :d AND seq = 0",
            {**key, "e": entity},
        ),
        step(
            "UPDATE corpus.segments SET speaker_id = NULL "
            "WHERE item_id = :i AND document_id = :d AND seq = 0",
            key,
        ),
    )
    control(
        "g a second cleaned row superseding the listed one",
        step(
            "INSERT INTO corpus.documents (item_id, kind, variant, version, supersedes_id) "
            "VALUES (:i, 'transcript', 'cleaned', 99, :d)",
            key,
        ),
        step(
            "DELETE FROM corpus.documents "
            "WHERE item_id = :i AND version = 99 AND variant = 'cleaned'",
            key,
        ),
    )
    report["controls"] = controls
    report["state_after_controls_equal_before"] = state(engine) == s0
    print(
        "state after the controls equals before:",
        report["state_after_controls_equal_before"],
        flush=True,
    )

    out = rows.run_migration(engine, migration(), options={})
    s1 = state(engine)
    report["apply"] = {k: out.result.get(k) for k in ("counts", "receipts_by_table", "verify")}
    report["after"] = s1
    stamp("apply " + json.dumps(report["apply"], default=str), t0)
    undo = rows.undo_migration(engine, MID)
    report["undo"] = {k: undo.result.get(k) for k in ("receipts", "restored", "kept")}
    s2 = state(engine)
    report["undo_equals_before"] = {
        k: s2[k] == s0[k] for k in s0 if k not in ("status", "revision", "receipts_0084")
    }
    report["status_after_undo"] = s2["status"]
    report["revision"] = [s0["revision"], s1["revision"], s2["revision"]]
    report["restored_vs_receipts"] = restored_equal_to_receipts(engine)
    stamp("undo " + json.dumps(report["undo"]), t0)
    print(
        "undo equals before:",
        all(report["undo_equals_before"].values()),
        [k for k, v in report["undo_equals_before"].items() if not v],
        "status",
        s2["status"],
        "revision",
        report["revision"],
        flush=True,
    )
    print(
        "restored rows vs receipts (sha256 of the row's jsonb):",
        json.dumps(report["restored_vs_receipts"]),
        flush=True,
    )
    again = rows.run_migration(engine, migration(), options={})
    s3 = state(engine)
    report["reapply"] = {k: again.result.get(k) for k in ("counts", "receipts_by_table", "verify")}
    report["reapply_equals_first"] = {
        k: s3[k] == s1[k] for k in s1 if k not in ("receipts_0084", "revision")
    }
    print(
        "reapply equals first:",
        all(report["reapply_equals_first"].values()),
        [k for k, v in report["reapply_equals_first"].items() if not v],
        flush=True,
    )
    undo2 = rows.undo_migration(engine, MID)
    s4 = state(engine)
    report["second_undo_equals_before"] = all(
        s4[k] == s0[k] for k in s0 if k not in ("status", "revision", "receipts_0084")
    )
    print(
        "a second undo restores the before-state:",
        report["second_undo_equals_before"],
        "receipts",
        undo2.result.get("receipts"),
        flush=True,
    )

(OUT / f"measure_0084_{MODE}.json").write_text(
    json.dumps(report, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8"
)
print(f"MEASURE-0084 {MODE}: DONE", flush=True)
