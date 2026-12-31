"""Unit tests for the consumer catalog cache + O(1) slug index (perf remediation).

The cache must do two things and never a third: (1) serve repeated reads without reading the rows
again, (2) invalidate when the rows change (a stale catalog would silently hide new episodes), and
never (3) hand back a shared list a caller can mutate. resolve_slug must be O(1) over the cached
index and stay correct across an invalidation. The test corpus is written as files and imported
into the test database before the catalog reads it (``tests._corpus_rows``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache, slugs

pytestmark = [pytest.mark.unit]


def _write_episode(root: Path, *, stem: str, feed_id: str, episode_id: str) -> None:
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    doc = {
        "feed": {"feed_id": feed_id, "title": "Show"},
        "episode": {
            "episode_id": episode_id,
            "title": episode_id,
            "published_date": "2024-01-01T00:00:00",
        },
        "content": {"transcript_file_path": f"transcripts/{stem}.txt"},
    }
    (root / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")


def _spy_read(monkeypatch) -> list[int]:
    """Count real catalog reads of the rows so a cache HIT is provable, not assumed."""
    calls = [0]
    real = catalog_cache._catalog_rows

    def _counting(root: Path):
        calls[0] += 1
        return real(root)

    monkeypatch.setattr(catalog_cache, "_catalog_rows", _counting)
    return calls


def test_repeated_reads_read_the_rows_once(tmp_path: Path, monkeypatch) -> None:
    _write_episode(tmp_path, stem="0001", feed_id="f1", episode_id="e1")
    calls = _spy_read(monkeypatch)

    first = catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    for _ in range(5):
        catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)

    assert len(first) == 1
    assert calls[0] == 1, "the rows were read again on a cache hit"


def test_invalidates_when_the_rows_change(tmp_path: Path) -> None:
    """A new item row moves the token: the next read gets the previous catalog at once while the
    background builder rebuilds; reads after the rebuild reflect it. The row is written as the
    pipeline's corpus writer writes it, inside ``corpus_rows_settled`` (the API's own catalog
    functions), so the harness does not re-import and the ids stay, as in production."""
    from sqlalchemy import create_engine

    from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
    from tests._corpus_rows import corpus_rows_settled
    from tests._database import worker_database_url

    _write_episode(tmp_path, stem="0001", feed_id="f1", episode_id="e1")
    assert len(catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)) == 1
    url = worker_database_url()
    assert url is not None
    writer = create_engine(url)
    doc = {
        "feed": {"feed_id": "f1", "title": "Show"},
        "episode": {"episode_id": "e2", "title": "e2", "published_date": "2024-01-02T00:00:00"},
    }
    try:
        with corpus_rows_settled():
            assert len(catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)) == 1
            # Every request of the API notes what the token hides; a stale value is served only
            # from a token whose hidden set is known.
            catalog_cache.hidden_items()
            with writer.begin() as conn:
                source_id = ensure_source(conn, doc)
                upsert_item(conn, doc, source_id, metadata_relpath="metadata/0002.metadata.json")
            # A request past the token's hold reads the moved token.
            catalog_cache._held_token._held = None
            assert (
                len(catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)) == 1
            ), "no stale read"
            assert perf_cache.wait_for_rebuilds()
            after = catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
            assert len(after) == 2, "a stale catalog hid the new episode"
    finally:
        writer.dispose()


def test_returned_list_is_a_copy_callers_cannot_corrupt_the_cache(tmp_path: Path) -> None:
    _write_episode(tmp_path, stem="0001", feed_id="f1", episode_id="e1")
    _write_episode(tmp_path, stem="0002", feed_id="f1", episode_id="e2")

    first = catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    first.clear()  # a caller mutating its copy (e.g. /discover sorts in place)
    second = catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    assert len(second) == 2, "mutating a returned list corrupted the shared cache entry"


def test_the_last_run_catalog_is_the_catalog_on_rows(tmp_path: Path, monkeypatch) -> None:
    _write_episode(tmp_path, stem="0001", feed_id="f1", episode_id="e1")
    calls = _spy_read(monkeypatch)

    assert catalog_cache.cached_catalog_last_run(
        tmp_path, viewer=Viewer.ADMIN
    ) == catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    assert calls[0] == 1, "the last-run catalog read the rows a second time"


def test_resolve_slug_is_correct_and_survives_invalidation(tmp_path: Path) -> None:
    _write_episode(tmp_path, stem="0001", feed_id="f1", episode_id="e1")

    rows = catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    slug = slugs.slug_for_row(rows[0])
    resolved = slugs.resolve_slug(tmp_path, slug, viewer=Viewer.ADMIN)
    assert resolved is not None and resolved.episode_id == "e1"
    assert slugs.resolve_slug(tmp_path, "does-not-exist", viewer=Viewer.ADMIN) is None

    # After an ingest, a newly-added episode's slug resolves through the refreshed index.
    _write_episode(tmp_path, stem="0002", feed_id="f1", episode_id="e2")
    catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    slugs.resolve_slug(tmp_path, slug, viewer=Viewer.ADMIN)
    assert perf_cache.wait_for_rebuilds()
    new_row = next(
        r
        for r in catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
        if r.episode_id == "e2"
    )
    new_slug = slugs.slug_for_row(new_row)
    assert slugs.resolve_slug(tmp_path, new_slug, viewer=Viewer.ADMIN) is not None


def test_after_the_harness_re_imports_a_slug_resolves_to_the_new_rows(tmp_path: Path) -> None:
    """``tests._corpus_rows`` re-imports into emptied tables, so every item gets a new id (a real
    import keeps them). The stale_ok slug index must not serve the deleted rows to a test that
    writes after a read (Player #93)."""
    from sqlalchemy import select

    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import content_items

    _write_episode(tmp_path, stem="0001", feed_id="f1", episode_id="e1")
    slug = slugs.slug_for_row(catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)[0])
    before = slugs.resolve_slug(tmp_path, slug, viewer=Viewer.ADMIN)
    assert before is not None and before.item_id is not None

    _write_episode(tmp_path, stem="0002", feed_id="f1", episode_id="e2")
    after = slugs.resolve_slug(tmp_path, slug, viewer=Viewer.ADMIN)

    with read_connection(corpus_ro_engine()) as conn:
        live = set(conn.execute(select(content_items.c.item_id)).scalars())
    assert after is not None and after.item_id in live, "the slug resolved to a deleted item"
    assert after.item_id != before.item_id


def test_the_token_is_read_once_per_request_and_once_per_fresh_block(monkeypatch) -> None:
    """A request that reads the catalog several times pays one token query (the Player's
    round-trip budgets); the next request reads it again, and so does every call outside both
    (rights and audience get no window, database 2026-12-18). Inside ``fresh()`` (the operator's
    current reads and every cache build) a token from outside, or from an earlier block, is never
    reused: each outermost block reads
    it once, and its nested builds reuse that read within the hold (database's review R3)."""
    reads = [0]

    def read() -> float:
        reads[0] += 1
        return float(reads[0])

    clock = [100.0]
    monkeypatch.setattr(catalog_cache.time, "monotonic", lambda: clock[0])
    hold = catalog_cache._TokenHold(read, 2.0)

    with catalog_cache.request_scope():
        assert [hold(), hold(), hold()] == [1.0, 1.0, 1.0]
    assert reads[0] == 1
    with perf_cache.fresh():
        assert hold() == 2.0
        with perf_cache.fresh():
            assert hold() == 2.0
        assert hold() == 2.0
        clock[0] += 2.1
        assert hold() == 3.0
    with perf_cache.fresh():
        assert hold() == 4.0
        assert hold() == 4.0
    assert [hold(), hold()] == [5.0, 6.0]
    with catalog_cache.request_scope():
        assert [hold(), hold()] == [7.0, 7.0]
        clock[0] += 2.1
        assert hold() == 8.0
    with catalog_cache.request_scope():
        assert hold() == 9.0


def test_a_fresh_block_on_another_thread_reads_its_own_token(monkeypatch) -> None:
    """The block memo is per thread: a build on another thread, inside its own block, never takes
    this block's token."""
    import threading

    reads = [0]

    def read() -> float:
        reads[0] += 1
        return float(reads[0])

    hold = catalog_cache._TokenHold(read, 60.0)
    seen = []
    with perf_cache.fresh():
        assert hold() == 1.0

        def other() -> None:
            with perf_cache.fresh():
                seen.append(hold())

        worker = threading.Thread(target=other)
        worker.start()
        worker.join()
        assert hold() == 1.0
    assert seen == [2.0]


def test_a_settled_block_reads_the_token_once_and_serves_the_cached_catalog(
    tmp_path: Path, monkeypatch
) -> None:
    """``corpus_rows_settled``: the API's own functions, so a measured request pays no token query
    the API would not (the Player's round-trip budgets): one per request."""
    from tests._corpus_rows import corpus_rows_settled

    _write_episode(tmp_path, stem="0001", feed_id="f1", episode_id="e1")
    assert len(catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)) == 1
    reads = [0]
    real = catalog_cache._read_token

    def _counting() -> float:
        reads[0] += 1
        return real()

    monkeypatch.setattr(catalog_cache, "_read_token", _counting)
    with corpus_rows_settled(), catalog_cache.request_scope():
        for _ in range(3):
            assert len(catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)) == 1
    assert reads[0] == 1, "a settled request read the token more than once"


def test_two_threads_reading_two_corpora_import_one_at_a_time(tmp_path: Path, monkeypatch) -> None:
    """``tests._corpus_rows`` empties and imports the corpus tables for a read of another root. A
    route's worker threads and the perf cache's rebuild thread read at once; two imports
    interleaved committed one's rows between the other's deletes (Player's suite, 2026-11-27)."""
    import threading
    import time

    from tests import _corpus_rows

    roots = [tmp_path / "a", tmp_path / "b"]
    for n, root in enumerate(roots):
        _write_episode(root, stem="0001", feed_id=f"f{n}", episode_id=f"e{n}")
    inside = [0]
    most = [0]
    real = _corpus_rows._empty_corpus_tables

    def _probe(conn) -> None:  # type: ignore[no-untyped-def]
        inside[0] += 1
        most[0] = max(most[0], inside[0])
        time.sleep(0.2)
        real(conn)
        inside[0] -= 1

    monkeypatch.setattr(_corpus_rows, "_empty_corpus_tables", _probe)
    start = threading.Barrier(2)
    failed: list[BaseException] = []

    def _read(root: Path) -> None:
        # As a route's worker thread: inside a request, the only threads but the test's own and
        # the rebuild thread that import (an app's background reader reads the rows as they are).
        held = _corpus_rows._REQUEST_ROOT.set({"root": root, "live": True})
        start.wait()
        try:
            catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
        except BaseException as exc:  # noqa: BLE001 - reported below
            failed.append(exc)
        finally:
            _corpus_rows._REQUEST_ROOT.reset(held)

    threads = [threading.Thread(target=_read, args=(root,)) for root in roots]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failed, failed
    assert most[0] == 1, "two imports ran at once"


def test_an_unpublished_item_is_hidden_from_the_first_public_read_after_the_change(
    tmp_path: Path, monkeypatch
) -> None:
    """RFC-138 §3 (Player's review-show guard): the catalog is served stale while it rebuilds
    (``stale_ok``), so the first read after an unpublish filtered the old rows, which still said
    public, and a signed-out Discover named the show. Which items are not public is read fresh."""
    from types import SimpleNamespace

    perf_cache.clear()
    token = [1.0]
    hidden: list[set[int]] = [set()]
    audience = {1: "public", 2: "public"}
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: token[0])
    monkeypatch.setattr(
        catalog_cache,
        "_catalog_rows",
        lambda root: [SimpleNamespace(item_id=i, audience=a) for i, a in sorted(audience.items())],
    )
    monkeypatch.setattr(
        catalog_cache, "_not_public_items", lambda: frozenset(hidden[0]), raising=False
    )

    def public() -> list[int | None]:
        return [r.item_id for r in catalog_cache.cached_catalog(tmp_path, viewer=Viewer.PUBLIC)]

    assert public() == [1, 2]
    audience[2], hidden[0], token[0] = "review", {2}, 2.0  # the unpublish and its bump
    assert public() == [1]
    admin = catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
    assert [r.item_id for r in admin] == [1, 2]
    perf_cache.clear()


def test_an_unpublished_episodes_slug_resolves_for_no_public_reader_while_the_index_rebuilds(
    tmp_path: Path, monkeypatch
) -> None:
    """RFC-138 §3 (Player's review-show guard, 2026-12-12): the slug index is served stale while
    it rebuilds, and its rows' audience is the one before an unpublish, so the first public reads
    resolved the review episode's slug: the share page answered 200 where an unknown slug answers
    404. The rebuild is held until the reads are done, so the index read is the stale one."""
    import threading
    from types import SimpleNamespace

    perf_cache.clear()
    token = [1.0]
    hidden: list[set[int]] = [set()]
    audience = {1: "public", 2: "public"}
    rebuilt = threading.Event()

    def rows(_root: Path) -> list[SimpleNamespace]:
        if token[0] > 1.0:
            rebuilt.wait(timeout=10)
        return [
            SimpleNamespace(
                item_id=i,
                audience=a,
                feed_id="f1",
                episode_id=f"e{i}",
                metadata_relative_path=f"metadata/{i}.metadata.json",
            )
            for i, a in sorted(audience.items())
        ]

    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: token[0])
    monkeypatch.setattr(catalog_cache, "_catalog_rows", rows)
    monkeypatch.setattr(
        catalog_cache, "_not_public_items", lambda: frozenset(hidden[0]), raising=False
    )
    slug = slugs.episode_slug("f1", "e2", "metadata/2.metadata.json")
    try:
        # Twice: the first index built is dropped, the catalog's own build inside it moving the
        # namespace's generation; the second is kept, as a warm index is in production.
        for _ in range(2):
            assert slugs.resolve_slug(tmp_path, slug, viewer=Viewer.PUBLIC) is not None
        audience[2], hidden[0], token[0] = "review", {2}, 2.0  # the unpublish and its bump
        assert slugs.resolve_slug(tmp_path, slug, viewer=Viewer.PUBLIC) is None
        admin = slugs.resolve_slug(tmp_path, slug, viewer=Viewer.ADMIN)
        assert admin is not None and admin.item_id == 2
    finally:
        rebuilt.set()
        perf_cache.clear()
