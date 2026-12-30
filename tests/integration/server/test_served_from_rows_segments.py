"""Served from rows: an episode's timed transcript, ad stretches and turn starts read no file.

The app-validation corpus is imported into the test database (``tests._corpus_rows``); with
``PODCAST_CORPUS_SERVED_FROM_ROWS`` on, every ``app_episode_search`` reader is answered against a
corpus directory that does not exist and compared with the files' answer, times to the
millisecond: the readers round seconds back to milliseconds half up, as the rows store them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import app_episode_search as search, catalog_cache
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


@pytest.fixture()
def missing(tmp_path: Path) -> Path:
    return tmp_path / "no-corpus-here"


def _close(a: Iterable[int], b: Iterable[int]) -> bool:
    left, right = sorted(a), sorted(b)
    return len(left) == len(right) and left == right


def _segments_close(files: Sequence[Any], rows: Sequence[Any]) -> bool:
    return len(files) == len(rows) and all(
        (f[0], f[1], f[2].strip()) == r for f, r in zip(files, rows)
    )


def test_every_episodes_timed_transcript_ads_and_turns_from_rows_are_the_files(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = {
        r.metadata_relative_path: (
            search.episode_segments(APP_VALIDATION_CORPUS, r),
            search.episode_ad_spans(APP_VALIDATION_CORPUS, r),
            search.episode_turn_starts(APP_VALIDATION_CORPUS, r),
            search.episode_timeline(APP_VALIDATION_CORPUS, r),
        )
        for r in rows
    }
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        served = catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN)
        from_rows = {
            r.metadata_relative_path: (
                search.episode_segments(missing, r),
                search.episode_ad_spans(missing, r),
                search.episode_turn_starts(missing, r),
                search.episode_timeline(missing, r),
            )
            for r in served
        }
    assert set(from_rows) == set(files)
    timed = differ = with_ads = rows_with_ads = 0
    for key, (segs, ads, turns, timeline) in files.items():
        r_segs, r_ads, r_turns, r_timeline = from_rows[key]
        if segs is None:
            assert r_segs is None, key
            continue
        timed += 1
        with_ads += 1 if ads else 0
        rows_with_ads += 1 if r_ads else 0
        ok = (
            r_segs is not None
            and _segments_close(segs, r_segs)
            and _close([a for span in ads for a in span], [a for span in r_ads for a in span])
            and _close(turns, r_turns)
            and timeline[0] is not None
            and r_timeline[0] is not None
            and _segments_close(timeline[0], r_timeline[0])
        )
        differ += 0 if ok else 1
    assert (timed, differ) == (55, 0)
    # The ad count is the files' own: 15 with public alone, 46 with Common's ad_reads installed
    # (review of #2716), so no literal; the comparison needs some.
    assert rows_with_ads == with_ads > 0
    assert not missing.exists()


def test_a_translated_episode_serves_its_english_renders_segments(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """p10_e03 is Spanish with an English render: the metadata names ``p10_e03.txt``, the ``en``
    document (``corpus_documents.file_variant``), and the files serve its segments, not the
    Spanish ``raw`` ones."""
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        [row] = [
            r
            for r in catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN)
            if r.metadata_relative_path.endswith("p10_e03.metadata.json")
        ]
        segments = search.episode_segments(missing, row)
    assert segments is not None
    assert segments[0][2] == "Welcome back to Trail Sessions."


def test_the_batch_timelines_are_each_episodes_timeline_in_two_statements(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``episode_timelines`` (R2 of database's review): every served episode's timeline equals
    ``episode_timeline``'s, translated and ad-free-only ones included, read in two statements, the
    served variants and the segments, not five an episode. Segments with a speaker id (an installed
    speaker stage writes them) add the speakers' shown names: one statement for the batch, per
    ``intents.MAX_KEYS`` speakers."""
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    from podcast_scraper.db import transcript_segments
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    statements: list[str] = []
    lookups: list[int] = []
    shown_speakers = transcript_segments.shown_speakers

    def count(_conn: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        statements.append(statement)

    def counted(conn: Any, ids: Sequence[int]) -> dict[int, str]:
        lookups.append(len(ids))
        return shown_speakers(conn, ids)

    monkeypatch.setattr(transcript_segments, "shown_speakers", counted)
    with corpus_rows_settled():
        served = catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN)
        one_by_one = [search.episode_timeline(missing, r) for r in served]
        lookups.clear()
        event.listen(Engine, "before_cursor_execute", count)
        try:
            batch = search.episode_timelines(missing, served)
        finally:
            event.remove(Engine, "before_cursor_execute", count)
    assert sum(t[0] is not None for t in one_by_one) == 55
    assert batch == one_by_one
    assert len(lookups) <= 1
    assert len(statements) == 2 + len(lookups)
    assert search.episode_timelines(missing, []) == []
