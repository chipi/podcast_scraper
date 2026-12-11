"""The translation stage's metadata (#2776): the show's name, description and category once per
feed, and every non-English episode's title and description, also when its transcript is not
translated. The translator and the sentence splitter are stand-ins: the splitter is Common's
(``speaker_turns`` hook) and the translator a model server."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

from podcast_scraper import config, stage_hooks
from podcast_scraper.translation import factory
from podcast_scraper.translation.artifacts import load_translation_json
from podcast_scraper.translation.show_texts import load_show_translation, source_sha256
from podcast_scraper.workflow.translation_stage import (
    run_show_translation,
    run_translation_stage,
    STATUS_SKIPPED,
)

pytestmark = pytest.mark.unit

REL = "transcripts/01 - ep.txt"
ENGLISH = {
    "Sesiones de Sendero": "Trail Sessions.",
    "Caminos que perduran en la montaña.": "Trails that last in the mountains.",
    "Visita https://sendero.example/es para más.": "Visit https://sendero.example/es for more.",
    "Sociedad y cultura": "Society and culture.",
    "Senderismo": "Hiking.",
    "Construyendo senderos que duran": "Building Trails That Last.",
    "Hablamos con guardabosques.": "We talk to rangers.",
}


#: A sentence the stand-in translator fails on (the whole unit fails, as a model server's does).
UNTRANSLATABLE = "Un texto que el traductor no conoce."


class _Provider:
    """English from ``ENGLISH`` per sentence (``[en] <text>`` for one it has no entry for);
    ``UNTRANSLATABLE`` fails its unit."""

    MODEL_INPUT_TOKEN_LIMIT = 2048

    def __init__(self) -> None:
        self.sent: List[str] = []

    def translate_unit(self, unit: Any, **_kw: Any) -> Dict[str, Any]:
        out = []
        for s in unit.sentences:
            self.sent.append(s.text)
            if s.text == UNTRANSLATABLE:
                return {"alignment": "failed", "sentences": [], "metadata": {}}
            out.append({"sent_id": s.sent_id, "en_text": ENGLISH.get(s.text, f"[en] {s.text}")})
        return {"alignment": "sentence", "sentences": out, "metadata": {}}


class _Turn:
    def __init__(self, text: str) -> None:
        self.text = text

    def to_dict(self) -> Dict[str, Any]:
        # A sentence ends at . ! or ? followed by a space or the end (not inside a URL).
        spans = [
            m.span() for m in re.finditer(r".+?(?:[.!?](?=\s|$)|$)", self.text) if m.group().strip()
        ]
        sentences = []
        for i, (start, end) in enumerate(spans, start=1):
            while self.text[start].isspace():
                start += 1
            sentences.append({"sent_id": f"t0000.s{i:02d}", "char_start": start, "char_end": end})
        return {
            "turn_id": "t0000",
            "speaker_label": "x",
            "char_start": 0,
            "char_end": len(self.text),
            "sentences": sentences,
        }


class _Turns:
    def __init__(self, text: str) -> None:
        self.turns = [_Turn(text)]


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> _Provider:
    made = _Provider()
    monkeypatch.setattr(factory, "create_translation_provider", lambda _cfg: made)
    monkeypatch.setattr(
        stage_hooks,
        "speaker_turns",
        lambda segs, *, screenplay_text, max_sentence_words: _Turns(screenplay_text),
    )
    # No screenplay: the transcript is not translated, so only the metadata is.
    monkeypatch.setattr(stage_hooks, "screenplay", lambda _segs: None)
    return made


def _cfg(language: str = "es") -> config.Config:
    return config.Config(
        rss="https://example.com/feed.xml",
        translate_api_base="http://translator.invalid:8005/v1",
        translate_model="google/translategemma-12b-it",
        feed_declared_language=language,
    )


def _show(cfg: config.Config, feed_dir: Path, **kw: Any) -> Any:
    texts = {
        "title": "Sesiones de Sendero",
        "description": "Caminos que perduran en la montaña.",
        "category": "Sociedad y cultura",
    }
    texts.update(kw)
    return run_show_translation(cfg, feed_dir=feed_dir, feed_language=None, **texts)


class TestTheShowTexts:
    def test_a_spanish_show_gets_its_english_name_description_and_category(
        self, tmp_path: Path, provider: _Provider
    ) -> None:
        _show(_cfg(), tmp_path)
        doc = load_show_translation(tmp_path)
        assert doc is not None
        # The name ends as the source does (no full stop it never had).
        assert doc["title_en"] == "Trail Sessions"
        assert doc["title_source_sha256"] == source_sha256("Sesiones de Sendero")
        assert doc["description_en"] == "Trails that last in the mountains."
        # A translated category that names an Apple category takes Apple's spelling.
        assert (doc["category_en"], doc["category_how"]) == ("Society & Culture", "apple")
        assert doc["source_language"] == "es"
        assert doc["model"] == "google/translategemma-12b-it"

    def test_an_unchanged_show_is_not_sent_again_and_a_changed_text_alone_is(
        self, tmp_path: Path, provider: _Provider, caplog: pytest.LogCaptureFixture
    ) -> None:
        _show(_cfg(), tmp_path)
        provider.sent.clear()
        _show(_cfg(), tmp_path)
        assert provider.sent == []
        caplog.set_level("INFO")
        _show(_cfg(), tmp_path, category="Senderismo")
        assert provider.sent == ["Senderismo"]
        # The run's record of each text.
        assert (
            "{'title': 'reused', 'description': 'reused', 'category': 'translated'}" in caplog.text
        )
        doc = load_show_translation(tmp_path)
        assert doc is not None
        assert doc["title_en"] == "Trail Sessions"
        # Maps to no Apple category: its translation (the operator, §8 item 3).
        assert (doc["category_en"], doc["category_how"]) == ("Hiking", "translated")

    def test_an_apple_category_is_kept_without_a_call(
        self, tmp_path: Path, provider: _Provider
    ) -> None:
        _show(_cfg(), tmp_path, category="Society & Culture")
        doc = load_show_translation(tmp_path)
        assert doc is not None
        assert (doc["category_en"], doc["category_how"]) == ("Society & Culture", "apple")
        assert "Society & Culture" not in provider.sent

    def test_a_text_that_does_not_translate_is_null_and_the_rest_are_kept(
        self, tmp_path: Path, provider: _Provider
    ) -> None:
        _show(_cfg(), tmp_path, description=UNTRANSLATABLE)
        doc = load_show_translation(tmp_path)
        assert doc is not None
        assert doc["description_en"] is None
        assert doc["description_source_sha256"] == source_sha256(UNTRANSLATABLE)
        # The category is its own unit, so it is kept. (The name is not asserted: the
        # description's opening sentences are its context, so they share its unit's fate.)
        assert (doc["category_en"], doc["category_how"]) == ("Society & Culture", "apple")

    def test_an_english_show_or_no_translator_writes_nothing(
        self, tmp_path: Path, provider: _Provider
    ) -> None:
        assert _show(_cfg("en"), tmp_path) is None
        no_translator = config.Config(
            rss="https://example.com/feed.xml", feed_declared_language="es"
        )
        assert _show(no_translator, tmp_path) is None
        assert load_show_translation(tmp_path) is None
        assert provider.sent == []


class TestTheEpisodeTexts:
    def _episode(self, root: Path, **kw: Any) -> Any:
        (root / "transcripts").mkdir(parents=True, exist_ok=True)
        (root / REL).write_text("Hablamos con guardabosques. Y con nadie más hoy.", "utf-8")
        (root / "transcripts" / "01 - ep.segments.json").write_text(
            json.dumps([{"start": 0.0, "end": 1.0, "text": "Hablamos con guardabosques."}]),
            "utf-8",
        )
        texts = {
            "episode_title": "Construyendo senderos que duran",
            "episode_description": "Visita https://sendero.example/es para más.",
        }
        texts.update(kw)
        return run_translation_stage(
            _cfg(),
            transcript_relpath=REL,
            effective_output_dir=str(root),
            **texts,
        )

    def test_an_untranslated_transcript_still_gets_its_english_title_and_description(
        self, tmp_path: Path, provider: _Provider
    ) -> None:
        outcome = self._episode(tmp_path)
        assert (outcome.status, outcome.reason) == (STATUS_SKIPPED, "not_a_diarized_screenplay")
        doc = load_translation_json(REL, str(tmp_path))
        assert doc is not None
        assert doc.units == []
        assert (doc.status, doc.skip_reason) == ("skipped", "not_a_diarized_screenplay")
        assert doc.title_en == "Building Trails That Last"
        assert doc.title_source_sha256 == source_sha256("Construyendo senderos que duran")
        assert doc.description_en == "Visit https://sendero.example/es for more."
        assert doc.description_source_sha256 == source_sha256(
            "Visita https://sendero.example/es para más."
        )
        # The stage's metrics (the manifest block) record each text.
        assert outcome.metadata_texts == {
            "title": "translated",
            "description": "translated",
        }

    def test_an_unchanged_title_and_description_are_not_sent_again(
        self, tmp_path: Path, provider: _Provider
    ) -> None:
        self._episode(tmp_path)
        provider.sent.clear()
        outcome = self._episode(tmp_path)
        assert "Construyendo senderos que duran" not in provider.sent
        assert "Visita https://sendero.example/es para más." not in provider.sent
        assert outcome.metadata_texts == {"title": "reused", "description": "reused"}

    def test_a_description_that_loses_a_link_is_not_kept(
        self, tmp_path: Path, provider: _Provider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(
            ENGLISH, "Visita https://sendero.example/es para más.", "Visit the site for more."
        )
        outcome = self._episode(tmp_path)
        doc = load_translation_json(REL, str(tmp_path))
        assert doc is not None
        assert doc.description_en is None
        assert doc.title_en == "Building Trails That Last"
        assert outcome.metadata_texts["description"] == "lost_link"

    def test_the_gate_still_blocks_the_episode_and_says_why(
        self, tmp_path: Path, provider: _Provider
    ) -> None:
        from podcast_scraper.workflow.translation_stage import analysis_blocked_reason

        self._episode(tmp_path)
        reason = analysis_blocked_reason(
            _cfg(), transcript_relpath=REL, effective_output_dir=str(tmp_path)
        )
        assert reason is not None
        assert "the transcript was not translated (not_a_diarized_screenplay)" in reason
