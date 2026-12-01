"""The fixture feeds' alternate files exist, match the feeds, and the mock host serves them.

``scripts/tools/build_fixture_alternates.py`` writes them; ``scripts/build_corpus_feeds.py`` lists
them (RFC-136, Player PRD-049).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Iterator

import pytest
from defusedxml.ElementTree import parse as safe_parse

from tests.e2e.fixtures.e2e_http_server import E2EHTTPServer

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures"
VERSION = (FIXTURES / "FIXTURES_VERSION").read_text(encoding="utf-8").strip()
ALTERNATES = FIXTURES / "alternates" / VERSION
NS = {"podcast": "https://podcastindex.org/namespace/1.0"}


def _listed() -> list[tuple[str, str, str | None]]:
    out = []
    for feed in sorted((FIXTURES / "rss").glob("*_corpus.xml")):
        for alt in safe_parse(feed).getroot().iterfind(".//podcast:alternateEnclosure", NS):
            (source,) = alt.findall("podcast:source", NS)
            out.append((source.attrib["uri"], alt.attrib["type"], alt.attrib.get("length")))
    return out


@pytest.fixture(scope="module")
def host() -> Iterator[str]:
    server = E2EHTTPServer(port=0)
    server.start()
    try:
        yield str(server.base_url)
    finally:
        server.stop()


def test_the_feeds_list_the_three_shapes_and_each_file_is_there_at_its_stated_length() -> None:
    listed = _listed()
    assert sorted(t for _uri, t, _len in listed) == [
        "application/x-mpegURL",
        "audio/mpeg",
        "video/mp4",
    ]
    for uri, _mime, length in listed:
        path = ALTERNATES / uri.removeprefix("/alternates/")
        assert path.is_file(), f"{uri}: run scripts/tools/build_fixture_alternates.py"
        if length is not None:
            assert int(length) == path.stat().st_size, uri


def test_the_smaller_audio_is_smaller_than_the_episode() -> None:
    low = (ALTERNATES / "p09_e04_low.mp3").stat().st_size
    assert low < (FIXTURES / "audio" / VERSION / "p09_e04.mp3").stat().st_size * 0.5


@pytest.mark.parametrize(
    ("name", "content_type"),
    [
        ("p09_e04_low.mp3", "audio/mpeg"),
        ("p09_e03.mp4", "video/mp4"),
        ("p09_e02.m3u8", "application/vnd.apple.mpegurl"),
    ],
)
def test_the_mock_host_serves_each_file_with_its_type_and_ranges(
    host: str, name: str, content_type: str
) -> None:
    with urllib.request.urlopen(f"{host}/alternates/{name}") as resp:
        assert resp.status == 200
        assert resp.headers["Content-Type"] == content_type
        assert resp.read() == (ALTERNATES / name).read_bytes()
    ranged = urllib.request.Request(f"{host}/alternates/{name}", headers={"Range": "bytes=0-9"})
    with urllib.request.urlopen(ranged) as resp:
        assert (resp.status, len(resp.read())) == (206, 10)


def test_every_segment_the_hls_playlist_names_is_served(host: str) -> None:
    playlist = (ALTERNATES / "p09_e02.m3u8").read_text(encoding="utf-8")
    segments = [line for line in playlist.splitlines() if line and not line.startswith("#")]
    assert len(segments) >= 2 and playlist.rstrip().endswith("#EXT-X-ENDLIST")
    for segment in segments:
        with urllib.request.urlopen(f"{host}/alternates/{segment}") as resp:
            assert resp.headers["Content-Type"] == "video/mp2t"
            assert resp.read() == (ALTERNATES / segment).read_bytes()


def test_a_name_outside_the_allowed_kinds_is_refused(host: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(f"{host}/alternates/p09_e03.svg")
    assert err.value.code == 403
