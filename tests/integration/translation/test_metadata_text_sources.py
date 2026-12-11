"""The episode title and description the translation stage translates and hashes are the strings
the episode's metadata file stores (#2776 step 4, review B2).

The import serves ``description_en`` only when ``description_source_sha256`` is the sha256 of the
description the metadata holds. The RSS parser has two description extractors: the metadata's
(``extract_episode_metadata``, one line) and the episode model's (``extract_episode_description``,
paragraphs kept). They agree on one paragraph and differ on two, so a stage that hashed the
model's never matched a multi-paragraph description, and it was never served in English.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest
from defusedxml.ElementTree import fromstring

from podcast_scraper import config
from podcast_scraper.rss.parser import create_episode_from_item, extract_episode_metadata
from podcast_scraper.translation.show_texts import source_sha256
from podcast_scraper.workflow import metadata_generation
from tests.conftest import create_test_feed

pytestmark = pytest.mark.integration

FEED_URL = "https://example.com/feed.xml"
ITEM = """<item>
  <title>Construyendo senderos que duran</title>
  <guid>guid-b2</guid>
  <description><![CDATA[<p>Hola mundo.</p><p>Segundo parrafo.</p>]]></description>
  <enclosure url="https://example.com/ep.mp3" type="audio/mpeg" length="1"/>
</item>"""


def test_the_stage_hashes_the_description_the_metadata_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = fromstring(ITEM)
    episode = create_episode_from_item(item, 1, FEED_URL)
    stored_description = extract_episode_metadata(item, FEED_URL)[0]
    # The case that broke: the two extractors differ on a two-paragraph description.
    assert episode.description != stored_description

    seen: Dict[str, Any] = {}
    monkeypatch.setattr(
        metadata_generation, "run_translation_stage", lambda _cfg, **kw: seen.update(kw)
    )
    monkeypatch.setattr(metadata_generation, "analysis_blocked_reason", lambda *_a, **_k: None)
    cfg = config.Config(
        rss=FEED_URL,
        output_dir=str(tmp_path),
        generate_metadata=True,
        metadata_format="json",
        feed_declared_language="es",
        translate_api_base="http://translator.invalid:8005/v1",
        translate_model="google/translategemma-12b-it",
    )
    path = metadata_generation.generate_episode_metadata(
        feed=create_test_feed(language="es"),
        episode=episode,
        feed_url=FEED_URL,
        cfg=cfg,
        output_dir=str(tmp_path),
        episode_description=stored_description,
    )
    assert path is not None
    stored = json.loads(Path(path).read_text(encoding="utf-8"))["episode"]

    assert seen, "the translation stage was not called"
    assert source_sha256(seen["episode_description"]) == source_sha256(stored["description"])
    assert source_sha256(seen["episode_title"]) == source_sha256(stored["title"])
