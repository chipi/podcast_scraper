"""The fresh review's open items, measured in one rolled-back transaction on rhx_clone_rebuild4:
before 0085's apply, 0085's apply and verify (``rows.apply_dry_run``), after it, then rollback.

- M1, the embeddings: each of the 134 items' search documents as the index build makes them
  (``rows_source.item_docs_from_rows`` with the build's default chunk sizes, keyed by
  ``two_tier_rows.embedding_key``), against the stored ``embeddings`` rows of each model. Per kind:
  rows whose ``text_hash`` matches the document's text (current), rows whose text changed
  (stale), documents with no row (missing), and rows whose document is gone (orphaned). The
  before-apply counts are the baseline, and the difference is 0085's.
- Bar 5: for 273 and 2974, the stored map after the apply against an independent rebuild from
  the documents after the apply (``admap_rebuild.removed``, not the migration's code); whether the
  raw body less the stored ranges is the ad-free body; ``source_length`` against the raw length.
- Bar 6: uncut items' turns documents derived again through ``stage_hooks.turns_document_from_rows``
  against their stored ones.

Ids and counts only; no text is printed.

    env PYTHONPATH=<public wt>/src TMPDIR=<scratch> python post_apply_checks.py PUBLIC_WT COMMON_WT
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import gate85
from sqlalchemy import text

TURNS_SAMPLE = 5


def docs_by_key(conn, items, settings):
    from podcast_scraper.db.embeddings import text_hash
    from podcast_scraper.search.rows_source import item_docs_from_rows
    from podcast_scraper.search.two_tier_rows import embedding_key

    out = {}
    for item_id, natural in items:
        for doc_id, body, meta in item_docs_from_rows(conn, item_id, **settings):
            key = embedding_key(doc_id, meta, natural)
            if key is not None:
                out[key] = (item_id, text_hash(body))
    return out


def stored_rows(conn, keys, model):
    by_kind = defaultdict(list)
    for kind, obj in keys:
        by_kind[kind].append(obj)
    found = {}
    for kind, objs in by_kind.items():
        for obj, h in conn.execute(
            text(
                "SELECT object_id, text_hash FROM corpus.embeddings"
                " WHERE model = :m AND kind = :k AND object_id = ANY(:o)"
            ),
            {"m": model, "k": kind, "o": objs},
        ):
            found[(kind, obj)] = h
    return found


def classify(docs, stored, old_keys):
    tally = Counter()
    ids = defaultdict(list)
    for key, (_item, h) in docs.items():
        if key not in stored:
            tally[(key[0], "missing")] += 1
            ids[(key[0], "missing")].append(key[1])
        elif stored[key] == h:
            tally[(key[0], "current")] += 1
        else:
            tally[(key[0], "stale")] += 1
            ids[(key[0], "stale")].append(key[1])
    for key in old_keys - set(docs):
        if key in stored:
            tally[(key[0], "orphaned")] += 1
            ids[(key[0], "orphaned")].append(key[1])
    return tally, ids


def maps_check(conn, items):
    from admap_consistent import less
    from admap_rebuild import removed, segs

    for item in items:
        body = conn.execute(
            text("SELECT body FROM corpus.podcast_ad_maps WHERE item_id = :i"), {"i": item}
        ).scalar_one()
        raw_s, ad_s = segs(conn, item, "raw"), segs(conn, item, "adfree")
        raw, ad = "".join(raw_s), "".join(ad_s)
        stored = [list(r[:2]) for r in body["excised_ranges"]]
        rebuilt = removed(raw_s, ad_s)
        rebuilt = [list(r) for r in rebuilt] if rebuilt is not None else None
        print(
            f"bar 5 item {item}: stored [start, end) {stored}; independent rebuild {rebuilt};"
            f" equal {stored == rebuilt}; raw less stored == ad-free"
            f" {less(raw, body['excised_ranges']) == ad}; source_length {body['source_length']}"
            f" raw length {len(raw)} equal {body['source_length'] == len(raw)}"
        )


def turns_check(conn, cut_items):
    from podcast_scraper import stage_hooks

    picked = (
        conn.execute(
            text(
                "SELECT s.item_id FROM corpus.item_sidecars s WHERE s.kind = 'turns'"
                " AND NOT (s.item_id = ANY(:cut)) ORDER BY s.item_id LIMIT :n"
            ),
            {"cut": sorted(cut_items), "n": TURNS_SAMPLE},
        )
        .scalars()
        .all()
    )
    same = 0
    for item in picked:
        stored = conn.execute(
            text("SELECT body FROM corpus.item_sidecars WHERE item_id = :i AND kind = 'turns'"),
            {"i": item},
        ).scalar_one()
        meta = conn.execute(
            text(
                "SELECT ci.language, (SELECT f.transcript_path FROM corpus.audio_fingerprints f"
                " WHERE f.item_id = ci.item_id AND f.transcript_path IS NOT NULL"
                " ORDER BY f.recorded_at DESC NULLS LAST, f.digest LIMIT 1) AS transcript_path"
                " FROM corpus.content_items ci WHERE ci.item_id = :i"
            ),
            {"i": item},
        ).one()
        raw_doc = conn.execute(
            text(
                "SELECT d.document_id FROM corpus.documents d WHERE d.item_id = :i"
                " AND d.kind = 'transcript' AND d.variant = 'raw' AND NOT EXISTS"
                " (SELECT 1 FROM corpus.documents s WHERE s.supersedes_id = d.document_id)"
            ),
            {"i": item},
        ).scalar_one()
        seg_rows = conn.execute(
            text(
                "SELECT s.item_id, s.seq, s.start_ms, s.end_ms, s.speaker_label, s.text,"
                " s.voice_id, s.speaker_role, s.voice_type FROM corpus.segments s"
                " WHERE s.item_id = :i AND s.document_id = :d ORDER BY s.seq"
            ),
            {"i": item, "d": raw_doc},
        ).all()
        doc, how = stage_hooks.turns_document_from_rows(
            seg_rows, meta.language, meta.transcript_path
        )
        equal = doc is not None and json.dumps(doc, sort_keys=True) == json.dumps(
            stored, sort_keys=True
        )
        same += equal
        print(
            f"bar 6 uncut item {item}: derived {'none (' + how + ')' if doc is None else 'yes'};"
            f" equal {equal}"
        )
    print(f"bar 6: {same} of {len(picked)} uncut items reproduce their stored turns")


def main(public: Path, common: Path) -> int:
    sys.path.insert(0, str(public / "docs/wip/changes/0081_bridge_ids_on_their_rows"))
    from shim import load

    load(str(common))
    from sqlalchemy import create_engine

    from podcast_scraper.config import Config
    from podcast_scraper.db.settings import normalize_url
    from podcast_scraper.search.two_tier_rows import config_build_settings
    from podcast_scraper.upgrade import rows
    from podcast_scraper.upgrade.migrations import m0085_asr_loops_cut as m
    from podcast_scraper.upgrade.registry import get_migrations

    if not any(x.id == m.MIGRATION_ID for x in get_migrations()):
        print("STOP: 0085 is not registered in this worktree")
        return 2
    build = config_build_settings(Config())
    settings = {k: build[k] for k in ("target_tokens", "overlap_tokens")}
    print("build settings:", settings, "configured model:", build["model_id"])
    listed = json.loads(m.AsrLoopsCutMigration().list_file.read_text())
    engine = create_engine(normalize_url(gate85.migrator_url()), pool_size=1, max_overflow=0)
    try:
        with engine.connect() as conn:
            print("database:", conn.execute(text("SELECT current_database()")).scalar())
            items = conn.execute(
                text(
                    "SELECT item_id, natural_id FROM corpus.content_items"
                    " WHERE item_id = ANY(:i) ORDER BY item_id"
                ),
                {"i": [int(x) for x in _item_ids(listed)]},
            ).all()
            print("items:", len(items))
            models = conn.execute(
                text(
                    "SELECT model, count(*) FROM corpus.embeddings"
                    " WHERE kind IN ('transcript', 'insight', 'quote')"
                    " GROUP BY model ORDER BY 2 DESC"
                )
            ).all()
            print(
                "embedding models (transcript, insight, quote rows):",
                [(str(a), int(b)) for a, b in models],
            )
            before = docs_by_key(conn, items, settings)
            try:
                rows.apply_dry_run(conn, m.AsrLoopsCutMigration(), {})
                print("apply: verify passed")
            except rows.VerifyFailed as exc:
                print("apply: verify failed:", str(exc)[:200])
                conn.rollback()
                return 1
            after = docs_by_key(conn, items, settings)
            keys = set(before) | set(after)
            for model, _n in models:
                stored = stored_rows(conn, keys, model)
                tb, _ib = classify(before, stored, set())
                ta, ia = classify(after, stored, set(before))
                print(f"M1 model {model}:")
                for kind in sorted({k for k, _ in tb} | {k for k, _ in ta}):
                    b = {c: tb[(kind, c)] for c in ("current", "stale", "missing") if tb[(kind, c)]}
                    a = {
                        c: ta[(kind, c)]
                        for c in ("current", "stale", "missing", "orphaned")
                        if ta[(kind, c)]
                    }
                    print(f"  {kind}: before {b}; after {a}")
                for (kind, cls), objs in sorted(ia.items()):
                    was_current = [
                        o
                        for o in objs
                        if (kind, o) in before and stored.get((kind, o)) == before[(kind, o)][1]
                    ]
                    print(
                        f"  after {kind} {cls}: {len(objs)}; of them current before the apply"
                        f" (0085's): {len(was_current)} {sorted(was_current)}"
                    )
            maps_check(conn, sorted(m.REBUILT_MAPS))
            turns_check(conn, {i for i, _ in items})
            conn.rollback()
            print("rolled back")
    finally:
        engine.dispose()
    return 0


def _item_ids(listed):
    entries = listed.get("items", listed) if isinstance(listed, dict) else listed
    out = []
    for e in entries:
        out.append(e["item_id"] if isinstance(e, dict) else e)
    return out


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
