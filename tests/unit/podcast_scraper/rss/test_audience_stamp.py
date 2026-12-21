"""The one-time stamp of ``audience`` on every feeds.spec entry (RFC-138 §7 step 1): a dry run that
lists the feeds, an apply that keeps the comments and the previous file, a receipt of both
hashes, and a refusal rather than a guess."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from podcast_scraper.rss.audience_stamp import stamp_file, StampRefused
from podcast_scraper.rss.feeds_spec import load_feeds_spec_file

_SPEC = """\
# The operator's feeds.
feeds:
  # The first show.
  - url: https://a.example/feed.xml
    max_episodes: 3
  - https://b.example/feed.xml
  - url: https://c.example/feed.xml
    audience: review
"""


def _write(tmp_path: Path, text: str, name: str = "feeds.spec.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_the_dry_run_lists_the_feeds_and_writes_nothing(tmp_path: Path) -> None:
    path = _write(tmp_path, _SPEC)
    receipt = stamp_file(path, "public", dry_run=True)
    assert receipt.stamped == ["https://a.example/feed.xml", "https://b.example/feed.xml"]
    assert receipt.kept == ["https://c.example/feed.xml"]
    assert path.read_text(encoding="utf-8") == _SPEC
    assert not list(tmp_path.glob("*.before-audience"))


def test_the_apply_stamps_every_entry_without_one_and_keeps_the_comments(tmp_path: Path) -> None:
    path = _write(tmp_path, _SPEC)
    stamp_file(path, "public", dry_run=False)
    text = path.read_text(encoding="utf-8")
    assert "# The operator's feeds." in text and "# The first show." in text
    feeds = load_feeds_spec_file(path).feeds
    assert [(f.url, f.audience) for f in feeds] == [
        ("https://a.example/feed.xml", "public"),
        ("https://b.example/feed.xml", "public"),
        ("https://c.example/feed.xml", "review"),
    ]
    assert feeds[0].max_episodes == 3


def test_the_receipt_has_both_hashes_and_the_previous_file_is_kept(tmp_path: Path) -> None:
    path = _write(tmp_path, _SPEC)
    receipt = stamp_file(path, "public", dry_run=False)
    assert receipt.sha256_before == hashlib.sha256(_SPEC.encode()).hexdigest()
    assert receipt.sha256_after == hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt.undo_path is not None
    assert Path(receipt.undo_path).read_text(encoding="utf-8") == _SPEC


def test_stamping_a_stamped_spec_changes_nothing(tmp_path: Path) -> None:
    path = _write(tmp_path, _SPEC)
    stamp_file(path, "public", dry_run=False)
    once = path.read_text(encoding="utf-8")
    receipt = stamp_file(path, "public", dry_run=False)
    assert receipt.stamped == [] and path.read_text(encoding="utf-8") == once


def test_a_flow_style_entry_is_refused_and_nothing_written(tmp_path: Path) -> None:
    text = "feeds:\n  - {url: https://a.example/feed.xml}\n"
    path = _write(tmp_path, text)
    with pytest.raises(StampRefused):
        stamp_file(path, "public", dry_run=False)
    assert path.read_text(encoding="utf-8") == text


def test_an_entry_with_a_nested_list_is_stamped_once(tmp_path: Path) -> None:
    text = (
        "feeds:\n"
        "  - url: https://a.example/feed.xml\n"
        "    known_hosts:\n"
        "      - Ana\n"
        "      - Bo\n"
        "  - https://b.example/feed.xml\n"
        "_comment: after the list\n"
    )
    path = _write(tmp_path, text)
    stamp_file(path, "public", dry_run=False)
    feeds = load_feeds_spec_file(path).feeds
    assert [(f.audience, f.known_hosts) for f in feeds] == [
        ("public", ["Ana", "Bo"]),
        ("public", None),
    ]


def test_a_json_spec_is_stamped(tmp_path: Path) -> None:
    spec = {
        "_comment": "kept",
        "feeds": ["https://a.example/feed.xml", {"url": "https://b.example/x"}],
    }
    path = _write(tmp_path, json.dumps(spec), "feeds.spec.json")
    stamp_file(path, "public", dry_run=False)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["_comment"] == "kept"
    assert [f["audience"] for f in stored["feeds"]] == ["public", "public"]


def test_the_stamp_writes_only_audience(tmp_path: Path) -> None:
    path = _write(tmp_path, _SPEC)
    before = yaml.safe_load(_SPEC)["feeds"]
    stamp_file(path, "public", dry_run=False)
    after = yaml.safe_load(path.read_text(encoding="utf-8"))["feeds"]
    for old, new in zip(before, after):
        old = {"url": old} if isinstance(old, str) else old
        assert {k: v for k, v in new.items() if k != "audience"} == {
            k: v for k, v in old.items() if k != "audience"
        }


def test_another_audience_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StampRefused):
        stamp_file(_write(tmp_path, _SPEC), "everyone", dry_run=True)
