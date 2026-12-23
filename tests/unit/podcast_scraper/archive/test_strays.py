"""#216: leftover upload objects are listed by age, and only the listed ones are removed."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from podcast_scraper.archive import strays

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


def test_only_objects_older_than_the_minimum_age_are_listed():
    entries = [
        ("sha256/aa/bb/x.mp3.1a2b3c4d.upload", 10, "2026-12-21T01:00:00.123456789Z"),
        ("sha256/aa/bb/y.mp3.931ee77b.abc1234.partial", 4, "2026-12-23T11:30:00Z"),
    ]
    report = strays.find_strays(entries, now=NOW, min_age_s=strays.DEFAULT_MIN_AGE_S)
    assert [s.rel_key for s in report.listed] == ["sha256/aa/bb/x.mp3.1a2b3c4d.upload"]
    assert report.too_new == 1


def test_an_unreadable_time_is_never_listed():
    report = strays.find_strays([("k.partial", 1, "yesterday")], now=NOW)
    assert report.listed == [] and report.too_new == 1


class _Backend:
    def __init__(self, fail=()):
        self.deleted: list[str] = []
        self.fail = set(fail)

    def delete_key(self, key):
        if key in self.fail:
            return False
        self.deleted.append(key)
        return True


def test_removal_deletes_exactly_the_listed_objects_and_reports_a_failure():
    report = strays.find_strays(
        [("a.partial", 1, "2026-12-01T00:00:00Z"), ("b.upload", 2, "2026-12-01T00:00:00Z")],
        now=NOW,
    )
    backend = _Backend(fail={"b.upload"})
    strays.remove_strays(backend, report)
    assert backend.deleted == ["a.partial"]
    assert [s.rel_key for s in report.failed] == ["b.upload"]
    assert "removed 1, failed 1" in report.summary(applied=True)
