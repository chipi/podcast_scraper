"""0077: a summary for the served items whose stored reply did not parse, on rows."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import Engine

from podcast_scraper.db.corpus_rows import item_row
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_migrations,
    corpus_revision,
    migration_receipts,
    migration_runs,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import (
    m0068_summaries_from_stored_replies as m68,
    m0077_summaries_from_unparsed_replies as m,
)
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowContext,
    RowResult,
    RowsRefused,
    run_migration,
    undo_migration,
    VerifyFailed,
)
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode, _news
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.search.test_rows_source import _REGISTRY, _write

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

FEED_URL = "https://feeds.example/show.rss"

# The three shapes item 30's replies had, in synthetic text: a bullet without its closing quote
# before the newline and "]"; a complete object followed by a second one; a raw newline before a
# string's closing quote.
SHAPE_A = '{\n  "title": "Story A",\n  "bullets": [\n    "First A.",\n    "Second A.",\n    "Third A.\n  ]\n}'
SHAPE_B = (
    '{"title": "Story B", "bullets": ["First B.", "Second B.", "Third B."]}\n\n'
    '{"title": "Story B again", "bullets": ["Unused."]}'
)
SHAPE_C = '{"title": "Story C", "bullets": ["First C.", "Second C.", "Third C.\n"]}'
OTHER = '{"title": "Held", "bullets": ["Held one.", "Held two."]}'
UNPARSED = "this reply holds no JSON at all"

# one item: (kind, reply, state of the row's summary: "none" | "other" | "same", served)
Seed = Tuple[str, str, str, bool]


def _block(reply: str, state: str) -> Optional[Dict[str, Any]]:
    if state == "none":
        return None
    return m68.new_summary(OTHER if state == "other" else reply)


@pytest.fixture
def engine(url: str) -> Iterator[Engine]:  # noqa: F811
    eng = create_engine(normalize_url(url))
    yield eng
    with eng.begin() as c:
        for table in reversed(corpus_metadata.sorted_tables):
            if table is corpus_revision:
                c.execute(corpus_revision.update().values(revision=0))
            else:
                c.execute(table.delete())
    eng.dispose()


@pytest.fixture
def migrator(engine: Engine) -> Iterator[Engine]:
    made = migrator_engine(worker_database_url())
    yield made
    made.dispose()


def _seed(engine: Engine, root: Path, seeds: List[Seed]) -> List[str]:
    """Import the podcast items, insert the news items beside them; the natural ids, in order."""
    docs: Dict[int, Dict[str, Any]] = {}
    for n, (kind, reply, state, _served) in enumerate(seeds, 1):
        if kind != m.PODCAST:
            continue
        doc = _episode(guid=f"guid-{n}", episode_id=f"ep-{n}", title=f"Episode {n}")
        doc["feed"]["url"] = FEED_URL
        block = _block(reply, state)
        if block is not None:
            doc["summary"] = block
        docs[n] = doc
    for number, doc in docs.items():
        _write(root, f"000{number} - {doc['episode']['title']}", doc, body="Hello there. " * 20)
    if docs:
        with engine.begin() as c:
            report = import_corpus(c, root, registry=_REGISTRY, unlisted="review")
        assert [r for r in report.refused if r[0].startswith("feeds/")] == []
    with engine.begin() as c:
        source_id = c.execute(select(content_items.c.source_id).limit(1)).scalar()
    ids: List[str] = []
    for n, (kind, reply, state, served) in enumerate(seeds, 1):
        if kind == m.PODCAST:
            ids.append(f"ep-{n}")
            continue
        fields: Dict[str, Any] = {
            "item_id": f"item:news_article:{n:04d}",
            "url": f"https://www.example.com/a/{n}",
            "title": f"Headline {n}",
        }
        block = _block(reply, state)
        if block is not None:
            fields["summary"] = str(m68.row_keys(m.NEWS, block)["summary"])
        if not served:
            fields["serveable"] = "none"
        row = item_row(_news(**fields))
        assert row["served"] == (1 if served else 0)
        with engine.begin() as c:
            if source_id is None:
                raise AssertionError("a news item needs a source: seed a podcast item first")
            c.execute(content_items.insert().values(**row, source_id=source_id))
        ids.append(row["natural_id"])
    return ids


def _write_snapshot(out: Path, items: Dict[str, Tuple[str, str]]) -> Path:
    """A snapshot directory by hand: ``{natural_id: (reply, content_type)}``."""
    out.mkdir(parents=True, exist_ok=True)
    listed: Dict[str, Any] = {}
    for natural_id, (reply, content_type) in items.items():
        name = hashlib.sha256(natural_id.encode("utf-8")).hexdigest()[:24] + ".txt"
        body = reply.encode("utf-8")
        (out / name).write_bytes(body)
        listed[natural_id] = {
            "file": name,
            "sha256": hashlib.sha256(body).hexdigest(),
            "trace_id": f"trace-{natural_id}",
            "start": "2026-12-10T10:00:00+00:00",
            "content_type": content_type,
        }
    manifest = {"migration": m.MIGRATION_ID, "items": listed, "omitted": {}}
    (out / m.MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
    return out


def _attrs(engine: Engine) -> Dict[str, Any]:
    with engine.connect() as c:
        return {
            r.natural_id: r.type_attrs
            for r in c.execute(select(content_items.c.natural_id, content_items.c.type_attrs))
        }


def _receipts(engine: Engine) -> int:
    with engine.connect() as c:
        return int(
            c.execute(
                select(func.count())
                .select_from(
                    migration_receipts.join(
                        corpus_migrations,
                        corpus_migrations.c.migration_id == migration_receipts.c.migration_id,
                    )
                )
                .where(corpus_migrations.c.natural_id == m.MIGRATION_ID)
            ).scalar_one()
        )


def _run_statuses(engine: Engine) -> List[str]:
    with engine.connect() as c:
        return list(
            c.execute(
                select(migration_runs.c.status)
                .where(migration_runs.c.natural_id == m.MIGRATION_ID)
                .order_by(migration_runs.c.run_id)
            ).scalars()
        )


def _run(
    migrator: Engine,
    snap: Optional[Path],
    migration: Optional[m.SummariesFromUnparsedRepliesMigration] = None,
    **kw: Any,
) -> Any:
    options = {"reply_snapshot": str(snap)} if snap is not None else {}
    return run_migration(
        migrator, migration or m.SummariesFromUnparsedRepliesMigration(), options=options, **kw
    )


def _snapshot_of(tmp_path: Path, ids: List[str], seeds: List[Seed]) -> Path:
    return _write_snapshot(tmp_path / "snap", {nid: (s[1], s[0]) for nid, s in zip(ids, seeds)})


def _line(episode: str, start: str, content: str) -> str:
    return json.dumps(
        {
            "episode": episode,
            "trace_id": f"trace-{episode}-{start}",
            "start": start,
            "content": content,
        }
    )


def test_the_three_reply_shapes_parse_valid_with_their_bullets() -> None:
    for reply in (SHAPE_A, SHAPE_B, SHAPE_C):
        block = m68.new_summary(reply)
        assert block["schema_status"] == "valid", reply[:20]
        assert len(block["bullets"]) == 3


def test_a_podcast_and_a_news_item_with_no_summary_get_exactly_the_summary_keys(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        (m.PODCAST, SHAPE_A, "none", True),
        (m.NEWS, SHAPE_B, "none", True),
        (m.NEWS, SHAPE_C, "none", True),
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    before = _attrs(engine)
    assert not any(k.startswith("summary") for nid in ids for k in before[nid])
    outcome = _run(migrator, _snapshot_of(tmp_path, ids, seeds))
    after = _attrs(engine)
    podcast = m68.row_keys(m.PODCAST, m68.new_summary(SHAPE_A))
    assert set(podcast) == {"summary_title", "summary_bullets", "summary_text", "summary_short"}
    assert after[ids[0]] == {**before[ids[0]], **podcast}
    assert after[ids[0]]["summary_bullets"] == ["First A.", "Second A.", "Third A."]
    assert after[ids[1]] == {**before[ids[1]], "summary": "First B. Second B."}
    assert after[ids[2]] == {**before[ids[2]], "summary": "First C. Second C."}
    counts = outcome.result["counts"]
    assert counts == {
        "items": 3,
        "written": 3,
        "already_new": 0,
        "podcast_written": 1,
        "news_written": 2,
    }
    assert outcome.receipts == 3 and _receipts(engine) == 3
    assert outcome.result["verify"]["ok"] is True


def test_a_row_in_the_manifest_that_holds_another_summary_refuses_naming_it(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        (m.PODCAST, SHAPE_A, "none", True),
        (m.PODCAST, SHAPE_B, "other", True),
        (m.NEWS, SHAPE_C, "other", True),
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    before = _attrs(engine)
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, _snapshot_of(tmp_path, ids, seeds))
    assert ids[1] in str(refused.value) and ids[2] in str(refused.value)
    assert ids[0] not in str(refused.value)
    assert _attrs(engine) == before
    assert _receipts(engine) == 0
    assert _run_statuses(engine) == ["refused"]


def test_a_row_already_holding_the_new_summary_is_counted_not_written(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        (m.PODCAST, SHAPE_A, "none", True),
        (m.PODCAST, SHAPE_B, "same", True),
        (m.NEWS, SHAPE_C, "same", True),
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    before = _attrs(engine)
    outcome = _run(migrator, _snapshot_of(tmp_path, ids, seeds))
    counts = outcome.result["counts"]
    assert (counts["items"], counts["already_new"], counts["written"]) == (3, 2, 1)
    assert counts["podcast_written"] == 1 and counts["news_written"] == 0
    after = _attrs(engine)
    assert after[ids[1]] == before[ids[1]] and after[ids[2]] == before[ids[2]]
    assert after[ids[0]] != before[ids[0]]
    assert outcome.receipts == 1


def test_undo_restores_every_row_and_a_new_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        (m.PODCAST, SHAPE_A, "none", True),
        (m.NEWS, SHAPE_B, "none", True),
        (m.NEWS, SHAPE_C, "none", True),
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    snap = _snapshot_of(tmp_path, ids, seeds)
    before = _attrs(engine)
    _run(migrator, snap)
    applied = _attrs(engine)
    assert applied != before
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == 3
    assert json.dumps(_attrs(engine), sort_keys=True) == json.dumps(before, sort_keys=True)
    assert _receipts(engine) == 3
    _run(migrator, snap)
    assert _attrs(engine) == applied
    assert _receipts(engine) == 6


def test_a_second_apply_is_refused_and_the_receipts_stay(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [(m.PODCAST, SHAPE_A, "none", True), (m.NEWS, SHAPE_B, "none", True)]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    snap = _snapshot_of(tmp_path, ids, seeds)
    _run(migrator, snap)
    applied = _attrs(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, snap)
    assert _receipts(engine) == 2
    assert _attrs(engine) == applied


def test_a_reply_file_edited_after_the_snapshot_refuses_naming_it(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [(m.PODCAST, SHAPE_A, "none", True), (m.NEWS, SHAPE_B, "none", True)]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    snap = _snapshot_of(tmp_path, ids, seeds)
    name = json.loads((snap / m.MANIFEST).read_text("utf-8"))["items"][ids[1]]["file"]
    (snap / name).write_text(SHAPE_C, "utf-8")
    before = _attrs(engine)
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, snap)
    assert name in str(refused.value) and ids[1] in str(refused.value)
    assert _attrs(engine) == before
    assert _receipts(engine) == 0


def test_a_manifest_item_with_no_row_or_another_type_refuses_naming_it(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [(m.PODCAST, SHAPE_A, "none", True)]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    gone = _write_snapshot(
        tmp_path / "gone",
        {ids[0]: (SHAPE_A, m.PODCAST), "ep-missing": (SHAPE_B, m.PODCAST)},
    )
    before = _attrs(engine)
    with pytest.raises(RowsRefused, match="ep-missing"):
        _run(migrator, gone)
    typed = _write_snapshot(tmp_path / "typed", {ids[0]: (SHAPE_A, m.NEWS)})
    with pytest.raises(RowsRefused, match=ids[0]):
        _run(migrator, typed)
    assert _attrs(engine) == before
    assert _receipts(engine) == 0


def test_a_stray_or_missing_reply_file_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [(m.PODCAST, SHAPE_A, "none", True)]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    snap = _snapshot_of(tmp_path, ids, seeds)
    (snap / "stray.txt").write_text("an extra reply", "utf-8")
    with pytest.raises(RowsRefused, match="stray.txt"):
        _run(migrator, snap)
    (snap / "stray.txt").unlink()
    name = json.loads((snap / m.MANIFEST).read_text("utf-8"))["items"][ids[0]]["file"]
    (snap / name).unlink()
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, snap)
    assert name in str(refused.value) and ids[0] in str(refused.value)
    assert _receipts(engine) == 0


def test_the_run_is_refused_without_a_reply_snapshot_or_with_another_migrations(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _seed(engine, tmp_path / "corpus", [(m.PODCAST, SHAPE_A, "none", True)])
    with pytest.raises(RowsRefused, match="--reply-snapshot"):
        _run(migrator, None)
    other = tmp_path / "other"
    other.mkdir()
    (other / m.MANIFEST).write_text(
        json.dumps({"migration": m68.MIGRATION_ID, "items": {}}), "utf-8"
    )
    with pytest.raises(RowsRefused, match="not this migration's"):
        _run(migrator, other)
    with pytest.raises(RowsRefused, match="unreadable"):
        _run(migrator, tmp_path / "nowhere")


def test_a_dry_run_writes_nothing(engine: Engine, migrator: Engine, tmp_path: Path) -> None:
    seeds: List[Seed] = [(m.PODCAST, SHAPE_A, "none", True)]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    before = _attrs(engine)
    outcome = _run(migrator, _snapshot_of(tmp_path, ids, seeds), dry_run=True)
    assert outcome.result["counts"]["written"] == 1
    assert _attrs(engine) == before


def test_verify_fails_and_rolls_back_when_a_written_row_is_altered(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    class Altering(m.SummariesFromUnparsedRepliesMigration):
        def apply_rows(self, ctx: RowContext) -> RowResult:
            result = super().apply_rows(ctx)
            where = content_items.c.natural_id == "ep-1"
            attrs = dict(
                ctx.conn.execute(select(content_items.c.type_attrs).where(where)).scalar_one()
            )
            attrs["summary_title"] = "Altered"
            ctx.conn.execute(content_items.update().where(where).values(type_attrs=attrs))
            return result

    seeds: List[Seed] = [(m.PODCAST, SHAPE_A, "none", True)]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    before = _attrs(engine)
    with pytest.raises(VerifyFailed):
        _run(migrator, _snapshot_of(tmp_path, ids, seeds), Altering())
    assert _attrs(engine) == before
    assert _receipts(engine) == 0


def test_make_reply_snapshot_keeps_only_served_rows_with_no_summary_and_says_why_for_the_rest(
    engine: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        (m.PODCAST, SHAPE_A, "none", True),  # in
        (m.NEWS, SHAPE_B, "none", True),  # in: the later reply wins
        (m.NEWS, SHAPE_C, "other", True),  # holds a summary
        (m.NEWS, SHAPE_C, "none", False),  # not served
        (m.NEWS, UNPARSED, "none", True),  # parse not valid
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    replies = tmp_path / "replies.jsonl"
    early, late = "2026-12-09T10:00:00+00:00", "2026-12-10T10:00:00+00:00"
    replies.write_text(
        "\n".join(
            [_line(ids[0], late, SHAPE_A)]
            + [_line(ids[1], early, UNPARSED), _line(ids[1], late, SHAPE_B)]
            + [_line(nid, late, s[1]) for nid, s in list(zip(ids, seeds))[2:]]
            + [_line("ep-gone", late, SHAPE_A)]
        )
        + "\n",
        "utf-8",
    )
    out = tmp_path / "snapshot"
    manifest = m.make_reply_snapshot(engine, replies, out)
    assert manifest["migration"] == m.MIGRATION_ID
    assert sorted(manifest["items"]) == sorted(ids[:2])
    assert manifest["omitted"] == {
        "ep-gone": "no row",
        ids[2]: "row holds a summary",
        ids[3]: "not served",
        ids[4]: "parse not valid",
    }
    entry = manifest["items"][ids[1]]
    assert entry["content_type"] == m.NEWS
    assert entry["start"] == late
    assert entry["trace_id"] == f"trace-{ids[1]}-{late}"
    body = (out / entry["file"]).read_bytes()
    assert body == SHAPE_B.encode("utf-8")
    assert entry["sha256"] == hashlib.sha256(body).hexdigest()
    assert json.loads((out / m.MANIFEST).read_text("utf-8")) == manifest
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(out / entry["file"]).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(out / m.MANIFEST).st_mode) == 0o600
    assert sorted(p.name for p in out.glob("*.txt")) == sorted(
        e["file"] for e in manifest["items"].values()
    )


def test_a_snapshot_made_by_the_maker_applies(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [(m.PODCAST, SHAPE_A, "none", True), (m.NEWS, SHAPE_C, "none", True)]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    replies = tmp_path / "replies.jsonl"
    replies.write_text(
        "\n".join(_line(nid, "2026-12-10T10:00:00+00:00", s[1]) for nid, s in zip(ids, seeds))
        + "\n",
        "utf-8",
    )
    out = tmp_path / "snapshot"
    m.make_reply_snapshot(engine, replies, out)
    outcome = _run(migrator, out)
    assert outcome.result["counts"]["written"] == 2


def test_the_module_command_makes_the_snapshot_as_corpus_ro_and_prints_no_reply_text(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """Prod's image carries ``src`` only, so the snapshot is made by ``python -m`` on this module."""
    seeds: List[Seed] = [(m.PODCAST, SHAPE_A, "none", True), (m.NEWS, SHAPE_C, "other", True)]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    replies = tmp_path / "replies.jsonl"
    replies.write_text(
        "\n".join(_line(nid, "2026-12-10T10:00:00+00:00", s[1]) for nid, s in zip(ids, seeds))
        + "\n",
        "utf-8",
    )
    monkeypatch.setattr(m, "corpus_ro_engine", lambda: engine)
    out = tmp_path / "snapshot"
    assert m.main(["--replies", str(replies), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    report = json.loads(printed)
    assert report["kept"] == [ids[0]]
    assert report["omitted_by_reason"] == {"row holds a summary": 1}
    assert report["replies_sha256"] == hashlib.sha256(replies.read_bytes()).hexdigest()
    assert json.loads((out / m.MANIFEST).read_text("utf-8"))["items"].keys() == {ids[0]}
    assert SHAPE_A not in printed


def test_the_printed_and_kept_hash_is_of_the_bytes_the_maker_parsed(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """The replies file changing after the maker read it does not move the hash it reports."""
    seeds: List[Seed] = [(m.PODCAST, SHAPE_A, "none", True)]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    replies = tmp_path / "replies.jsonl"
    replies.write_text(_line(ids[0], "2026-12-10T10:00:00+00:00", SHAPE_A) + "\n", "utf-8")
    parsed = hashlib.sha256(replies.read_bytes()).hexdigest()
    real = m.make_reply_snapshot

    def then_rewritten(*args: Any) -> Dict[str, Any]:
        manifest = real(*args)
        replies.write_text("rewritten after the read\n", "utf-8")
        return manifest

    monkeypatch.setattr(m, "corpus_ro_engine", lambda: engine)
    monkeypatch.setattr(m, "make_reply_snapshot", then_rewritten)
    out = tmp_path / "snapshot"
    assert m.main(["--replies", str(replies), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["replies_sha256"] == parsed
    assert json.loads((out / m.MANIFEST).read_text("utf-8"))["replies_sha256"] == parsed
