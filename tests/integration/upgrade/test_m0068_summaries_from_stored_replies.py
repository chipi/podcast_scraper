"""0068: the summaries the reply sanitiser cut, rebuilt from each item's stored reply, on rows."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from datetime import datetime, timezone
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
from podcast_scraper.upgrade.migrations import m0068_summaries_from_stored_replies as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
)
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode, _news
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.search.test_rows_source import _REGISTRY, _write

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

FEED_URL = "https://feeds.example/show.rss"
FIXTURE_REPLY = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "summary"
    / "vllm_reply_mentions_transcript.txt"
).read_text(encoding="utf-8")
PLAIN_REPLY = '{"title": "Plain", "bullets": ["Plain one.", "Plain two."]}'
# The old sanitiser deleted from "Transcript" to the next period, here the decimal point: the JSON
# no longer parses, and prod stored the sanitised text as the summary (the 10 raw news rows).
BREAKS_OLD_PARSE = (
    '{"title": "The Transcript leak", "bullets": ["First bullet is whole", '
    '"Second bullet is whole"], "score": 0.5}'
)
CUT_STRING = (
    '{"title": "Cut", "bullets": ["A leaked transcript was read on air, the host said.", '
    '"Her newsletter broke the story first.", "Third bullet is whole."]}'
)


def _reply(n: int) -> str:
    return (
        f'{{"title": "Story {n}", "bullets": ["Bullet {n} mentions a transcript from the call.", '
        f'"Her newsletter {n} broke it first.", "Third bullet {n} is whole."]}}'
    )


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


def _state_block(reply: str, state: str) -> Dict[str, Any]:
    if state == "old":
        return m.old_summary(reply)
    if state == "new":
        return m.new_summary(reply)
    return m.new_summary('{"title": "Else", "bullets": ["Something else entirely.", "And more."]}')


def _news_text(reply: str, state: str) -> str:
    if state == "other":
        return "something else entirely"
    return str(m.row_keys("news_article", _state_block(reply, state))["summary"])


# one item: (kind, reply, the state its row is seeded in)
Seed = Tuple[str, str, str]


def _seed(engine: Engine, root: Path, seeds: List[Seed]) -> List[str]:
    """Import the podcast items, insert the news items beside them; the natural ids, in order."""
    docs: Dict[int, Dict[str, Any]] = {}
    for n, (kind, reply, state) in enumerate(seeds, 1):
        if kind != "podcast_episode":
            continue
        doc = _episode(guid=f"guid-{n}", episode_id=f"ep-{n}", title=f"Episode {n}")
        doc["feed"]["url"] = FEED_URL
        doc["summary"] = _state_block(reply, state)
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
    for n, (kind, reply, state) in enumerate(seeds, 1):
        if kind == "podcast_episode":
            ids.append(f"ep-{n}")
            continue
        doc = _news(
            item_id=f"item:news_article:{n:04d}",
            url=f"https://www.example.com/a/{n}",
            title=f"Headline {n}",
            summary=_news_text(reply, state),
        )
        row = item_row(doc)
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


def _run(migrator: Engine, snap: Optional[Path], **kw: Any) -> Any:
    options = {"reply_snapshot": str(snap)} if snap is not None else {}
    return run_migration(migrator, m.SummariesFromStoredRepliesMigration(), options=options, **kw)


def _snapshot_of(
    tmp_path: Path, ids: List[str], seeds: List[Seed], skip: Tuple[int, ...] = ()
) -> Path:
    items = {
        nid: (reply, kind)
        for i, (nid, (kind, reply, _state)) in enumerate(zip(ids, seeds))
        if i not in skip
    }
    return _write_snapshot(tmp_path / "snap", items)


def test_a_podcast_item_cut_by_the_old_path_gets_the_bullets_the_model_wrote(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [("podcast_episode", FIXTURE_REPLY, "old")]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    before = _attrs(engine)[ids[0]]
    assert [len(b) for b in before["summary_bullets"]] == [12, 28, 3, 274, 219, 271, 232, 265]
    outcome = _run(migrator, _snapshot_of(tmp_path, ids, seeds))
    after = _attrs(engine)[ids[0]]
    assert [len(b) for b in after["summary_bullets"]] == [256, 279, 270, 274, 219, 271, 232, 265]
    assert len(after["summary_bullets"]) == 8
    assert {k: v for k, v in after.items() if not k.startswith("summary_")} == {
        k: v for k, v in before.items() if not k.startswith("summary_")
    }
    assert after["summary_title"] == before["summary_title"]
    new = m.row_keys("podcast_episode", m.new_summary(FIXTURE_REPLY))
    assert {k: after[k] for k in new} == new
    counts = outcome.result["counts"]
    assert (counts["items"], counts["written"], counts["podcast_written"]) == (1, 1, 1)
    assert counts["summary_bullets_changed"] == 1
    assert outcome.receipts == 1 and _receipts(engine) == 1
    assert outcome.result["verify"]["ok"] is True


def test_a_news_item_that_showed_the_raw_reply_gets_its_first_two_bullets(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        ("podcast_episode", PLAIN_REPLY, "old"),
        ("news_article", BREAKS_OLD_PARSE, "old"),
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    assert m.new_summary(BREAKS_OLD_PARSE)["schema_status"] == "valid"
    assert m.old_summary(BREAKS_OLD_PARSE)["schema_status"] == "invalid"
    assert _attrs(engine)[ids[1]]["summary"] == '{"title": "The 5}'
    outcome = _run(migrator, _snapshot_of(tmp_path, ids, seeds))
    assert _attrs(engine)[ids[1]]["summary"] == "First bullet is whole Second bullet is whole"
    counts = outcome.result["counts"]
    assert (counts["written"], counts["news_written"], counts["summary_changed"]) == (1, 1, 1)


def test_a_news_item_with_a_cut_string_gets_the_whole_first_two_bullets(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        ("podcast_episode", PLAIN_REPLY, "old"),
        ("news_article", CUT_STRING, "old"),
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    assert _attrs(engine)[ids[1]]["summary"] != (
        "A leaked transcript was read on air, the host said. "
        "Her newsletter broke the story first."
    )
    _run(migrator, _snapshot_of(tmp_path, ids, seeds))
    assert _attrs(engine)[ids[1]]["summary"] == (
        "A leaked transcript was read on air, the host said. Her newsletter broke the story first."
    )


def test_items_whose_rows_equal_neither_path_refuse_the_whole_run(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        ("podcast_episode", _reply(1), "old"),
        ("podcast_episode", _reply(2), "other"),
        ("news_article", _reply(3), "other"),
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


def test_a_row_already_equal_to_the_new_output_is_counted_not_written(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        ("podcast_episode", _reply(1), "old"),
        ("podcast_episode", _reply(2), "new"),
        ("news_article", _reply(3), "old"),
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    already = _attrs(engine)[ids[1]]
    outcome = _run(migrator, _snapshot_of(tmp_path, ids, seeds))
    counts = outcome.result["counts"]
    assert (counts["items"], counts["already_new"], counts["written"]) == (3, 1, 2)
    assert _attrs(engine)[ids[1]] == already
    assert outcome.receipts == 2


def test_a_reply_file_edited_after_the_snapshot_refuses_naming_it(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        ("podcast_episode", _reply(1), "old"),
        ("podcast_episode", _reply(2), "old"),
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    snap = _snapshot_of(tmp_path, ids, seeds)
    manifest = json.loads((snap / m.MANIFEST).read_text("utf-8"))
    name = manifest["items"][ids[1]]["file"]
    (snap / name).write_text(_reply(9), "utf-8")
    before = _attrs(engine)
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, snap)
    assert name in str(refused.value) and ids[1] in str(refused.value)
    assert _attrs(engine) == before


def test_a_manifest_item_with_no_row_refuses_naming_it(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [("podcast_episode", _reply(1), "old")]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    snap = _write_snapshot(
        tmp_path / "snap",
        {ids[0]: (_reply(1), "podcast_episode"), "ep-missing": (_reply(2), "podcast_episode")},
    )
    before = _attrs(engine)
    with pytest.raises(RowsRefused, match="ep-missing"):
        _run(migrator, snap)
    assert _attrs(engine) == before
    assert _receipts(engine) == 0


def test_a_reply_file_the_manifest_does_not_list_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [("podcast_episode", _reply(1), "old")]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    snap = _snapshot_of(tmp_path, ids, seeds)
    (snap / "stray.txt").write_text("an extra reply", "utf-8")
    with pytest.raises(RowsRefused, match="stray.txt"):
        _run(migrator, snap)
    assert _receipts(engine) == 0


def test_a_listed_file_that_is_missing_refuses_naming_it_and_its_item(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [("podcast_episode", _reply(1), "old")]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    snap = _snapshot_of(tmp_path, ids, seeds)
    name = json.loads((snap / m.MANIFEST).read_text("utf-8"))["items"][ids[0]]["file"]
    (snap / name).unlink()
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, snap)
    assert name in str(refused.value) and ids[0] in str(refused.value)


def test_the_run_is_refused_without_a_reply_snapshot_or_with_another_migrations(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _seed(engine, tmp_path / "corpus", [("podcast_episode", _reply(1), "old")])
    with pytest.raises(RowsRefused, match="--reply-snapshot"):
        _run(migrator, None)
    other = tmp_path / "other"
    other.mkdir()
    (other / m.MANIFEST).write_text(json.dumps({"migration": "0063_x", "items": {}}), "utf-8")
    with pytest.raises(RowsRefused, match="not this migration's"):
        _run(migrator, other)
    with pytest.raises(RowsRefused, match="unreadable"):
        _run(migrator, tmp_path / "nowhere")


def test_a_second_apply_is_refused_and_the_receipts_stay(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [("podcast_episode", _reply(1), "old"), ("news_article", _reply(2), "old")]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    snap = _snapshot_of(tmp_path, ids, seeds)
    _run(migrator, snap)
    applied = _attrs(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, snap)
    assert _receipts(engine) == 2
    assert _attrs(engine) == applied


def test_undo_restores_every_row_and_a_new_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        ("podcast_episode", FIXTURE_REPLY, "old"),
        ("podcast_episode", _reply(2), "old"),
        ("news_article", _reply(3), "old"),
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
    # The undo reads the apply's receipts and leaves them as the record; a new apply adds its own.
    assert _receipts(engine) == 3
    _run(migrator, snap)
    assert _attrs(engine) == applied
    assert _receipts(engine) == 6


def test_a_dry_run_writes_nothing(engine: Engine, migrator: Engine, tmp_path: Path) -> None:
    seeds: List[Seed] = [("podcast_episode", _reply(1), "old")]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    before = _attrs(engine)
    outcome = _run(migrator, _snapshot_of(tmp_path, ids, seeds), dry_run=True)
    assert outcome.result["counts"]["written"] == 1
    assert _attrs(engine) == before


def _line(episode: str, start: str, content: str) -> str:
    return json.dumps(
        {
            "episode": episode,
            "trace_id": f"trace-{episode}-{start}",
            "start": start,
            "content": content,
        }
    )


def test_make_reply_snapshot_keeps_the_latest_reply_and_says_why_it_left_the_rest_out(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    seeds: List[Seed] = [
        ("podcast_episode", _reply(1), "old"),  # in: the later reply wins
        ("podcast_episode", _reply(2), "new"),  # already new
        ("podcast_episode", PLAIN_REPLY, "old"),  # old and new equal
    ]
    ids = _seed(engine, tmp_path / "corpus", seeds)
    replies = tmp_path / "replies.jsonl"
    replies.write_text(
        "\n".join(
            [
                _line(ids[0], "2026-12-10T10:00:00+00:00", _reply(1)),
                _line(ids[0], "2026-12-09T10:00:00+00:00", _reply(7)),
                _line("ep-gone", "2026-12-10T10:00:00+00:00", _reply(4)),
                _line(ids[1], "2026-12-10T10:00:00+00:00", _reply(2)),
                _line(ids[2], "2026-12-10T10:00:00+00:00", PLAIN_REPLY),
            ]
        )
        + "\n",
        "utf-8",
    )
    out = tmp_path / "snapshot"
    manifest = m.make_reply_snapshot(engine, replies, out)
    assert manifest["migration"] == m.MIGRATION_ID
    assert sorted(manifest["items"]) == [ids[0]]
    assert manifest["omitted"] == {
        "ep-gone": "no row",
        ids[1]: "already new",
        ids[2]: "paths equal",
    }
    entry = manifest["items"][ids[0]]
    assert entry["content_type"] == "podcast_episode"
    assert entry["start"] == "2026-12-10T10:00:00+00:00"
    assert entry["trace_id"] == f"trace-{ids[0]}-2026-12-10T10:00:00+00:00"
    body = (out / entry["file"]).read_bytes()
    assert body == _reply(1).encode("utf-8")
    assert entry["sha256"] == hashlib.sha256(body).hexdigest()
    assert json.loads((out / m.MANIFEST).read_text("utf-8")) == manifest
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(out / entry["file"]).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(out / m.MANIFEST).st_mode) == 0o600
    outcome = _run(migrator, out)
    assert outcome.result["counts"]["written"] == 1


def test_a_row_equal_to_neither_path_is_left_out_of_the_snapshot_and_named(
    engine: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine, tmp_path / "corpus", [("podcast_episode", _reply(1), "other")])
    replies = tmp_path / "replies.jsonl"
    replies.write_text(_line(ids[0], "2026-12-10T10:00:00+00:00", _reply(1)) + "\n", "utf-8")
    manifest = m.make_reply_snapshot(engine, replies, tmp_path / "snapshot")
    assert manifest["items"] == {}
    assert manifest["omitted"] == {ids[0]: "row equals neither path"}


def test_the_start_orders_replies_as_times_not_as_text() -> None:
    assert m._started("2026-12-10T10:00:00Z") == datetime(2026, 12, 10, 10, tzinfo=timezone.utc)
