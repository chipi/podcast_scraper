"""A feed run writes the show's English and each episode's English title and description (#2776).

``run_show_translation`` and the episode metadata are tested on their own in
``test_translation_stage_metadata``; this drives a whole feed through ``service.run`` (orchestration
calls ``run_show_translation`` once per feed, before the episodes), so the call site's wiring is
proven too (batch 3 item 12; item 10's check bypassed it). HTTP is mocked; the translator and the
sentence splitter are stand-ins, as in that file."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from podcast_scraper import config, downloader, stage_hooks
from podcast_scraper.rss.feeds_spec import RssFeedEntry
from podcast_scraper.translation import factory
from podcast_scraper.translation.show_texts import load_show_translation
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401

pytestmark = [
    pytest.mark.integration,
    pytest.mark.module_workflow,
    pytest.mark.usefixtures("over_rows"),
]


@pytest.fixture(autouse=True)
def _no_batch_finalized_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The extensions' ``batch_finalized`` hooks measure the served rows (Common's quality stages
    raise on a corpus with no GI); this test's pipeline writes none."""
    from podcast_scraper import stage_hooks

    monkeypatch.setattr(stage_hooks, "batch_finalized", lambda _parent: None)


_spec = importlib.util.spec_from_file_location(
    "parent_conftest", Path(__file__).parent.parent.parent / "conftest.py"
)
assert _spec is not None and _spec.loader is not None
_conftest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_conftest)

RSS_URL = "https://sendero.example/feed.xml"
TRANSCRIPT_URL = "https://sendero.example/ep1.txt"
# A second feed, in English: two feeds give the corpus layout (feeds/<id>/run_*), where the show's
# file lives.
EN_RSS_URL = "https://trails.example/feed.xml"
EN_TRANSCRIPT_URL = "https://trails.example/ep1.txt"
RSS = f"""<?xml version='1.0'?>
<rss xmlns:podcast="https://podcastindex.org/namespace/1.0">
  <channel>
    <title>Sesiones de Sendero</title>
    <language>es</language>
    <description>Caminos que perduran en la montaña.</description>
    <category>Senderismo</category>
    <item>
      <title>Construyendo senderos que duran</title>
      <description>Hablamos con guardabosques.</description>
      <podcast:transcript url="{TRANSCRIPT_URL}" type="text/plain" />
    </item>
  </channel>
</rss>""".strip()

ENGLISH = {
    "Sesiones de Sendero": "Trail Sessions.",
    "Caminos que perduran en la montaña.": "Trails that last in the mountains.",
    "Senderismo": "Hiking.",
    "Construyendo senderos que duran": "Building Trails That Last.",
    "Hablamos con guardabosques.": "We talk to rangers.",
}


class _Provider:
    MODEL_INPUT_TOKEN_LIMIT = 2048

    def __init__(self) -> None:
        self.sent: List[str] = []

    def translate_unit(self, unit: Any, **_kw: Any) -> Dict[str, Any]:
        out = []
        for s in unit.sentences:
            self.sent.append(s.text)
            out.append({"sent_id": s.sent_id, "en_text": ENGLISH.get(s.text, f"[en] {s.text}")})
        return {"alignment": "sentence", "sentences": out, "metadata": {}}


class _Turns:
    def __init__(self, text: str) -> None:
        spans = [
            m.span() for m in re.finditer(r".+?(?:[.!?](?=\s|$)|$)", text) if m.group().strip()
        ]
        sentences = [
            {"sent_id": f"t0000.s{i:02d}", "char_start": a, "char_end": b}
            for i, (a, b) in enumerate(spans, start=1)
        ]
        turn = {
            "turn_id": "t0000",
            "speaker_label": "x",
            "char_start": 0,
            "char_end": len(text),
            "sentences": sentences,
        }
        self.turns = [type("T", (), {"to_dict": lambda _self, t=turn: t})()]


def test_a_spanish_feed_run_writes_the_show_and_episode_english(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper import service

    made = _Provider()
    monkeypatch.setattr(factory, "create_translation_provider", lambda _cfg: made)
    monkeypatch.setattr(
        stage_hooks,
        "speaker_turns",
        lambda segs, *, screenplay_text, max_sentence_words: _Turns(screenplay_text),
    )
    # No screenplay: the transcript is not translated, so the episode gets its metadata only.
    monkeypatch.setattr(stage_hooks, "screenplay", lambda _segs: None)
    en_rss = _conftest.build_rss_xml_with_transcript("Trail Talk", EN_TRANSCRIPT_URL)
    responses = {
        downloader.normalize_url(RSS_URL): _conftest.create_rss_response(RSS, RSS_URL),
        downloader.normalize_url(TRANSCRIPT_URL): _conftest.create_transcript_response(
            "Hablamos con guardabosques sobre senderos.", TRANSCRIPT_URL
        ),
        downloader.normalize_url(EN_RSS_URL): _conftest.create_rss_response(en_rss, EN_RSS_URL),
        downloader.normalize_url(EN_TRANSCRIPT_URL): _conftest.create_transcript_response(
            "We talk about trails.", EN_TRANSCRIPT_URL
        ),
    }

    def fetch(url: str, *_a: Any, **_kw: Any) -> Any:  # noqa: F811
        resp = responses.get(downloader.normalize_url(url))
        if resp is None:
            raise AssertionError(f"Unexpected HTTP request: {url}")
        return resp

    corpus = tmp_path / "corpus"
    with (
        patch("podcast_scraper.downloader.fetch_url", side_effect=fetch),
        patch("podcast_scraper.downloader.fetch_rss_feed_url", side_effect=fetch),
    ):
        cfg = config.Config(
            rss_urls=[RssFeedEntry(url=RSS_URL), RssFeedEntry(url=EN_RSS_URL)],
            output_dir=str(corpus),
            max_episodes=1,
            auto_speakers=False,
            user_agent="test",
            timeout=30,
            translate_api_base="http://translator.invalid:8005/v1",
            translate_model="google/translategemma-12b-it",
        )
        result = service.run(cfg)
    assert result.success, result.error

    feed_dirs = {d.name: d for d in (corpus / "feeds").iterdir() if d.is_dir()}
    assert len(feed_dirs) == 2
    spanish = next(d for name, d in feed_dirs.items() if "sendero" in name)
    english = next(d for name, d in feed_dirs.items() if "trails" in name)
    assert load_show_translation(english) is None, "an English show gets no show.translation.json"
    show = load_show_translation(spanish)
    assert show is not None, "the feed run wrote no show.translation.json"
    assert show["source_language"] == "es"
    assert show["title_en"] == "Trail Sessions"
    assert show["description_en"] == "Trails that last in the mountains."

    ledgers = list(spanish.glob("run_*/transcripts/*.translation.json"))
    assert len(ledgers) == 1
    episode = json.loads(ledgers[0].read_text(encoding="utf-8"))
    assert episode["title_en"] == "Building Trails That Last"
    assert episode["description_en"] == "We talk to rangers."
    assert "Sesiones de Sendero" in made.sent
