"""This repository holds no real podcast feed, episode or media address (audit C9; the operator,
2026-12-24: "Yes, add the test").

``public_feed_hosts.sha256`` holds one SHA-256 per real host, of its lowercase name, so the
hosts are not written here either. A line is refused when it has a URL whose host hashes to one,
or a corpus path ``rss_<host>_<hash>`` whose host does. To add a host, append the SHA-256 of its
lowercase name. The failure names the file, the line and the hash's first 12 hex digits.

Allowed: an address that is an item's natural id, which a migration looks items up by, in the
frozen migration lists, 0072's reviewer verdicts, m0083's expected entries and m0083's test (the
operator, 2026-12-24: "clean text, keep keys"). Corpus paths are refused there too.

Limit: hosts are matched exactly, so another subdomain of a listed provider is not refused until
it is added.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
HASH_FILE = Path(__file__).with_name("public_feed_hosts.sha256")
URL_HOST = re.compile(r"https?://([A-Za-z0-9.-]+)")
PATH_HOST = re.compile(r"rss_([A-Za-z0-9.-]+\.[A-Za-z]{2,})_[0-9a-f]{6,}")
KEYS = re.compile(
    r"^(src/podcast_scraper/upgrade/lists/[^/]+\.json"
    r"|src/podcast_scraper/upgrade/verdicts/0072_published_names_completed\.tsv"
    r"|src/podcast_scraper/upgrade/migrations/m0083_segment_speakers_by_stored_label\.py"
    r"|tests/integration/upgrade/test_m0083_segment_speakers_by_stored_label\.py)$"
)
BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".pdf",
    ".gz",
    ".zip",
    ".woff",
    ".woff2",
    ".ttf",
    ".lance",
    ".npy",
    ".pkl",
    ".db",
    ".sqlite",
}


def load_hosts(path: Path) -> frozenset[str]:
    return frozenset(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )


def hits_in(line: str, hosts: frozenset[str], urls: bool = True) -> list[str]:
    """The hashes of every listed host addressed on ``line``; corpus paths only when not
    ``urls``."""
    found = []
    for pattern in (URL_HOST, PATH_HOST) if urls else (PATH_HOST,):
        for m in pattern.finditer(line):
            digest = hashlib.sha256(m.group(1).lower().rstrip(".").encode()).hexdigest()
            if digest in hosts:
                found.append(digest)
    return found


def _tracked_text_files() -> list[str]:
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout: the tracked files cannot be listed")
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True
    ).stdout.decode("utf-8")
    return [p for p in out.split("\0") if p and Path(p).suffix.lower() not in BINARY_SUFFIXES]


def test_no_tracked_file_holds_a_real_feed_address() -> None:
    hosts = load_hosts(HASH_FILE)
    offenders: list[str] = []
    for rel in _tracked_text_files():
        keyed = bool(KEYS.match(rel))
        try:
            text = (ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            found = hits_in(line, hosts, urls=not keyed)
            if found:
                offenders.append(f"{rel}:{n}: host {found[0][:12]}")
    assert not offenders, (
        "a real feed, episode or media address in public; the host is not printed, find it on"
        " the line:\n" + "\n".join(offenders)
    )


_HOST = "feeds.zyxwquorble.fm"  # made up: this file must not hold a real host


@pytest.mark.parametrize(
    ("line", "hit"),
    [
        (f'"url": "https://{_HOST}/show.xml"', True),
        (f"see http://{_HOST.upper()}/e/1.", True),
        (f"feeds/rss_{_HOST}_c63dc3c0/run_1", True),
        (f"https://other.{_HOST}/x", False),
        (f"rss_{_HOST}_nothex", False),
        ("https://feeds.example.com/podcast.xml", False),
    ],
)
def test_a_host_matches_in_a_url_or_a_corpus_path(line: str, hit: bool) -> None:
    hosts = frozenset({hashlib.sha256(_HOST.encode()).hexdigest()})
    assert bool(hits_in(line, hosts)) is hit


def test_a_key_file_may_hold_a_natural_id_address_but_not_a_corpus_path() -> None:
    hosts = frozenset({hashlib.sha256(_HOST.encode()).hexdigest()})
    assert not hits_in(f'"https://{_HOST}/e/1": {{}}', hosts, urls=False)
    assert hits_in(f"feeds/rss_{_HOST}_c63dc3c0/run_1", hosts, urls=False)
    assert KEYS.match("src/podcast_scraper/upgrade/lists/0085_asr_loops_cut.json")
    assert not KEYS.match("src/podcast_scraper/upgrade/outcomes/0085_asr_loops_cut.json")
