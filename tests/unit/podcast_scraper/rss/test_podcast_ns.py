"""RFC-136: the Podcasting 2.0 block of a channel and an item, from the shapes our feeds use."""

from __future__ import annotations

import pytest
from defusedxml.ElementTree import fromstring

from podcast_scraper.rss.parser import _channel_podcast_ns
from podcast_scraper.rss.podcast_ns import ELEMENTS_MAX, podcast_ns_block, tag_names

pytestmark = pytest.mark.unit

FEED = b"""<?xml version="1.0"?>
<rss version="2.0" xmlns:podcast="https://podcastindex.org/namespace/1.0"
     xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
<channel>
  <title>Show</title>
  <podcast:locked owner="a@example.org">no</podcast:locked>
  <podcast:guid>917393e3-1b1e-5cef-ace4-edaa54e1f810</podcast:guid>
  <podcast:medium>podcast</podcast:medium>
  <podcast:funding url="https://www.patreon.com/show">Support this Podcast</podcast:funding>
  <podcast:person
      role="Host"
      href="https://example.org/h"
      img="https://example.org/h.jpg">Hana Host</podcast:person>
  <podcast:location
      rel="creator"
      geo="geo:-1.30,36.83"
      osm="R9185096"
      country="ke">Nairobi</podcast:location>
  <podcast:updateFrequency rrule="FREQ=MONTHLY;INTERVAL=1">Monthly</podcast:updateFrequency>
  <podcast:podping usesPodping="true"/>
  <podcast:trailer
      url="https://example.org/t.mp3"
      pubdate="Mon, 01 Jan 2024 00:00:00 GMT"
      length="100"
      type="audio/mpeg">Trailer</podcast:trailer>
  <podcast:license>Tim Romero</podcast:license>
  <podcast:somethingNew a="b">kept</podcast:somethingNew>
  <itunes:new-feed-url>https://example.org/new.rss</itunes:new-feed-url>
  <item>
    <title>Ep</title>
    <itunes:season>2</itunes:season>
    <itunes:episodeType>full</itunes:episodeType>
    <podcast:episode display="Twelve">12</podcast:episode>
    <podcast:transcript
        url="https://example.org/t.vtt"
        type="text/vtt"
        language="en"
        rel="captions"/>
    <podcast:alternateEnclosure
        type="audio/x-m4a"
        bitrate="28000"
        title="Low quality"
        default="false">
      <podcast:source uri="https://example.org/low.m4a"/>
      <podcast:integrity type="sri" value="sha384-abc"/>
    </podcast:alternateEnclosure>
    <podcast:alternateEnclosure type="application/x-mpegURL" height="1080">
      <podcast:source uri="https://example.org/v.m3u8" contentType="application/x-mpegURL"/>
    </podcast:alternateEnclosure>
    <podcast:chapters url="https://example.org/c.json" type="application/json+chapters"/>
    <podcast:soundbite startTime="1180.0" duration="55.0">The bit</podcast:soundbite>
    <podcast:soundbite startTime="x" duration="55.0">Bad start</podcast:soundbite>
    <podcast:contentLink href="https://youtube.com/watch?v=1">Watch on YouTube</podcast:contentLink>
  </item>
  <item><title>Plain</title></item>
</channel>
</rss>"""


def _channel():
    return fromstring(FEED).find("channel")


def test_channel_block_keeps_every_element_in_order_and_types_the_known_ones() -> None:
    block = _channel_podcast_ns(FEED)
    assert block is not None
    tags = [e["tag"] for e in block["elements"]]
    assert tags[:3] == ["locked", "guid", "medium"]
    assert "somethingNew" in tags
    f = block["fields"]
    assert f["podcast_guid"] == "917393e3-1b1e-5cef-ace4-edaa54e1f810"
    assert f["locked"] == {"value": False, "owner": "a@example.org"}
    assert f["medium"] == "podcast"
    assert f["funding"] == [{"url": "https://www.patreon.com/show", "text": "Support this Podcast"}]
    assert f["people"][0] == {
        "name": "Hana Host",
        "role": "Host",
        "href": "https://example.org/h",
        "img": "https://example.org/h.jpg",
        "level": "show",
    }
    assert f["location"][0]["country"] == "ke"
    assert f["update_frequency"] == {"text": "Monthly", "rrule": "FREQ=MONTHLY;INTERVAL=1"}
    assert f["uses_podping"] is True
    assert f["trailers"][0]["length"] == 100
    assert f["new_feed_url"] == "https://example.org/new.rss"
    # A licence value that is a name is kept as stated; judging it is a later step.
    assert f["license"] == {"value": "Tim Romero"}


def test_item_block_types_alternates_chapters_soundbites_and_numbering() -> None:
    item = _channel().findall("item")[0]
    block = podcast_ns_block(item, level="episode")
    assert block is not None
    f = block["fields"]
    low, video = f["alternates"]
    assert low == {
        "type": "audio/x-m4a",
        "bitrate": 28000.0,
        "title": "Low quality",
        "default": False,
        "sources": [{"uri": "https://example.org/low.m4a"}],
        "integrity": {"type": "sri", "value": "sha384-abc"},
    }
    assert video["height"] == 1080
    assert video["sources"] == [
        {"uri": "https://example.org/v.m3u8", "content_type": "application/x-mpegURL"}
    ]
    assert f["chapters"] == {
        "url": "https://example.org/c.json",
        "type": "application/json+chapters",
    }
    # The soundbite whose start does not parse is left out of fields, not out of elements.
    assert f["soundbites"] == [{"start": 1180.0, "duration": 55.0, "title": "The bit"}]
    assert f["transcripts"][0] == {
        "url": "https://example.org/t.vtt",
        "type": "text/vtt",
        "language": "en",
        "rel": "captions",
    }
    assert f["content_links"] == [
        {"href": "https://youtube.com/watch?v=1", "text": "Watch on YouTube"}
    ]
    assert f["season"] == {"number": 2}
    assert f["episode"] == {"number": 12.0, "display": "Twelve"}
    assert f["episode_type"] == "full"


def test_an_item_with_nothing_has_no_block() -> None:
    assert podcast_ns_block(_channel().findall("item")[1], level="episode") is None
    assert podcast_ns_block(None, level="show") is None


def test_elements_are_capped() -> None:
    many = b"".join(b"<podcast:person>P%d</podcast:person>" % i for i in range(ELEMENTS_MAX + 5))
    xml = (
        b'<rss xmlns:podcast="https://podcastindex.org/namespace/1.0"><channel>'
        + many
        + b"</channel></rss>"
    )
    block = _channel_podcast_ns(xml)
    assert block is not None
    assert len(block["elements"]) == ELEMENTS_MAX


def test_tag_names() -> None:
    item = _channel().findall("item")[0]
    assert tag_names(podcast_ns_block(item, level="episode")) == [
        "alternateEnclosure",
        "chapters",
        "contentLink",
        "episode",
        "soundbite",
        "transcript",
    ]
    assert tag_names(None) == []
