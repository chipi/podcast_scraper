"""S2.4's title decision: the EPISODE title is translated by the episode's stage.

The SHOW name was kept untranslated by D-42 (ADR-157's evidence: the deployed model turns
`Sesiones de Sendero` into `Trail Sessions`). The operator amended D-42 on 2026-12-10: the app is
English and identity is the feed id, so the show name field is translated too, once per feed
(`run_show_translation`, #2776); inside the transcript the name stays as spoken (protected).

AND THE EPISODE TITLE HAS TO BE IN ENGLISH, per §5.4 C-6. The roster reads the title for
host/guest context and for NER candidate discovery, so passing a Spanish title to an English NER
points the §5.2 hazard — recall held at 2/2 while precision fell 67% to 18% — at the one input
naming trusts most. It is the same silent mismatch `naming_text` exists to prevent one level
down: both are strings, so nothing errors, the roster just resolves fewer voices.

BEST EFFORT, NEVER FATAL. A title is one short unit and is not part of the §5.3 completeness
gate. A failed title costs the roster some context and naming falls back to the source title; it
must never cost the episode its translation.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from podcast_scraper import config
from podcast_scraper.translation.artifacts import TranslationDocument
from podcast_scraper.workflow.translation_stage import _translate_title

pytestmark = pytest.mark.integration


class _Provider:
    """Returns a fixed English string for whatever unit it is given."""

    def __init__(self, out: str = "Trail Sessions, episode four") -> None:
        self.out = out
        self.seen: List[str] = []

    def translate_unit(self, unit: Any, **_kw: Any) -> Dict[str, Any]:
        self.seen.append(unit.source_text)
        return {
            "alignment": "sentence",
            "sentences": [{"sent_id": unit.sentences[0].sent_id, "en_text": self.out}],
            "metadata": {},
        }


class _Failing(_Provider):
    def translate_unit(self, unit: Any, **_kw: Any) -> Dict[str, Any]:
        raise RuntimeError("the translator is down")


class _Empty(_Provider):
    def translate_unit(self, unit: Any, **_kw: Any) -> Dict[str, Any]:
        return {"alignment": "failed", "sentences": [], "metadata": {"error": "no output"}}


def _cfg() -> config.Config:
    return config.Config(rss="https://e.com/f.xml", language="es")


class TestTheEpisodeTitleIsTranslated:
    def test_it_returns_the_english_title(self) -> None:
        provider = _Provider()
        got = _translate_title(_cfg(), provider, "Sesiones de Sendero, episodio cuatro", "es")
        assert got == "Trail Sessions, episode four"

    def test_the_title_is_what_was_SENT(self) -> None:
        """And it is sent with NO speaker label, like every other unit (D-24)."""
        provider = _Provider()
        _translate_title(_cfg(), provider, "Sesiones de Sendero, episodio cuatro", "es")
        assert provider.seen == ["Sesiones de Sendero, episodio cuatro"]

    def test_an_empty_title_is_not_sent_at_all(self) -> None:
        provider = _Provider()
        for title in ("", "   ", None):
            assert _translate_title(_cfg(), provider, title, "es") is None
        assert provider.seen == []


class TestItIsNeverFatal:
    def test_a_raising_provider_returns_None(self) -> None:
        """A failed title must not cost the episode its translation."""
        assert _translate_title(_cfg(), _Failing(), "Sesiones de Sendero", "es") is None

    def test_an_empty_translation_returns_None(self) -> None:
        assert _translate_title(_cfg(), _Empty(), "Sesiones de Sendero", "es") is None

    def test_a_whitespace_only_translation_returns_None(self) -> None:
        """Otherwise the roster gets a blank title, which is worse than the source one — it
        cannot tell "not translated" from "the episode has no title"."""
        assert _translate_title(_cfg(), _Provider(out="   "), "Sesiones", "es") is None


class TestTheTitleIsRecordedInTheLedger:
    def test_the_document_carries_it(self) -> None:
        doc = TranslationDocument(source_language="es", title_en="Trail Sessions")
        assert doc.to_dict()["title_en"] == "Trail Sessions"

    def test_it_survives_a_round_trip(self) -> None:
        raw = TranslationDocument(source_language="es", title_en="Trail Sessions").to_dict()
        assert TranslationDocument.from_dict(raw).title_en == "Trail Sessions"

    def test_an_absent_title_reads_as_None(self) -> None:
        """A ledger written before this field existed, and an English episode."""
        assert TranslationDocument.from_dict({"version": "1"}).title_en is None


# The title is never one of the ledger's units, a failed title leaves the transcript complete,
# and the show name only reaches the episode stage to be protected (its English is
# `run_show_translation`'s, D-42 as amended 2026-12-10): behaviour tests in
# tests/unit/podcast_scraper/workflow/test_translation_stage_metadata.py
# (`TestATranslatedTranscript`). They replaced reads of the stage's source text here (#2776
# review M3).
# `TestTheNamingStageReadsIt` lived here and is gone (2026-10-02): the naming stage it tested was
# reverted on the operator's instruction.


class TestTheTitleTravelsWithContext:
    """A one-sentence unit has no context, and a title is the shortest string in the episode.

    MEASURED, not theorised. Sent alone, the German fixture's `Wege Bauen, Die Bleiben` came back
    from the live model as "Building bridges, creating connections that last" — both nouns
    invented — while the same conversation in es/it/fr/pt produced the correct "Building Trails
    That Last." With the episode's opening sentences in the same unit it became "Building Paths
    That Last.", and all four others were unchanged.

    This module's own contract is "the unit is the translation CONTEXT; the sentence is the
    alignment atom" — the title simply was not using the mechanism that already existed.
    """

    def test_context_sentences_ride_in_the_same_unit(self) -> None:
        provider = _Provider()
        _translate_title(
            _cfg(),
            provider,
            "Wege Bauen, Die Bleiben",
            "de",
            [
                "Heute sprechen wir über Wegebau und Entwässerung auf steilen Hängen.",
                "Bankette am Hang sind nicht optional.",
            ],
        )
        # The provider records source_text; the context must be IN the text it was given.
        sent = provider.seen[-1]
        assert "Wege Bauen" in sent, sent
        assert "Entwässerung" in sent, "the context sentence never reached the model"

    def test_the_title_is_the_FIRST_sentence_so_the_answer_is_unambiguous(self) -> None:
        """Only `sentences[0]` is read back, so the title must be sent first."""
        provider = _Provider()
        _translate_title(
            _cfg(), provider, "Wege Bauen", "de", ["Ein Kontextsatz der lang genug ist."]
        )
        unit_text = provider.seen[-1]
        assert unit_text.index("Wege Bauen") < unit_text.index("Kontextsatz")

    def test_no_context_still_works(self) -> None:
        """Context is additive — an episode with none must behave exactly as before."""
        provider = _Provider()
        assert _translate_title(_cfg(), provider, "Sesiones de Sendero", "es", None) == provider.out
        assert _translate_title(_cfg(), provider, "Sesiones de Sendero", "es", []) == provider.out

    def test_blank_context_sentences_are_dropped(self) -> None:
        """A whitespace-only sentence would add an alignment slot carrying nothing."""
        provider = _Provider()
        _translate_title(_cfg(), provider, "Wege Bauen", "de", ["", "   ", "Echter Kontext hier."])
        assert provider.seen[-1].count("\n") <= 2, provider.seen[-1]
