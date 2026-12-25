"""A summary mode nobody chose never overrides a summary model someone did (batch 4 item 32).

``summary_mode_id`` defaults to the PROD mode, and ``summary_mode_precedence`` defaults to ``mode``,
so an explicit ``summary_model`` in a user's YAML was replaced by the default mode's model with no
word. A mode or a precedence that is set explicitly still decides as documented.
"""

from __future__ import annotations

from typing import Any, Dict
from unittest.mock import MagicMock, Mock, patch

import pytest

from podcast_scraper import config
from podcast_scraper.exceptions import ProviderConfigError
from podcast_scraper.providers.ml import summarizer
from podcast_scraper.providers.ml.model_registry import ModelRegistry

pytestmark = pytest.mark.unit

RSS = "https://example.com/feed.xml"
PEGASUS = summarizer.DEFAULT_SUMMARY_MODELS["pegasus-cnn"]
LED_LARGE = summarizer.DEFAULT_SUMMARY_MODELS["long"]
BART_BASE = summarizer.DEFAULT_SUMMARY_MODELS["bart-small"]
LED_BASE = summarizer.DEFAULT_SUMMARY_MODELS["long-fast"]
MAP_PARAMS = {"max_new_tokens": 150, "min_new_tokens": 30, "num_beams": 7}


@pytest.fixture(autouse=True)
def _no_test_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    # conftest selects the test_default profile, which pins summary_mode_id: null; these tests
    # need the real default, the PROD mode.
    monkeypatch.delenv("PODCAST_SCRAPER_PROFILE", raising=False)


def _cfg(**kw: Any) -> config.Config:
    return config.Config(rss=RSS, summary_provider="transformers", **kw)


def _selected(cfg: config.Config) -> tuple[str, str]:
    map_model = summarizer.select_summary_model(cfg)
    return map_model, summarizer.select_reduce_model(cfg, map_model)


def test_the_default_mode_is_the_prod_mode() -> None:
    cfg = _cfg()
    assert cfg.summary_mode_id == config.config_constants.PROD_DEFAULT_SUMMARY_MODE_ID
    assert "summary_mode_id" not in cfg.model_fields_set


def test_an_explicit_map_model_beats_the_default_mode() -> None:
    assert _selected(_cfg(summary_model="pegasus-cnn")) == (PEGASUS, LED_BASE)


def test_an_explicit_reduce_model_beats_the_default_mode() -> None:
    assert _selected(_cfg(summary_reduce_model="long")) == (BART_BASE, LED_LARGE)


def test_both_explicit_models_beat_the_default_mode() -> None:
    assert _selected(_cfg(summary_model="pegasus-cnn", summary_reduce_model="long")) == (
        PEGASUS,
        LED_LARGE,
    )


def test_a_profile_model_overridden_by_the_user_is_the_one_selected() -> None:
    cfg = config.Config(rss=RSS, profile="airgapped_thin", summary_model="pegasus-cnn")
    assert cfg.summary_provider == "transformers"
    assert summarizer.select_summary_model(cfg) == PEGASUS


def test_no_explicit_model_keeps_the_default_mode() -> None:
    assert _selected(_cfg()) == (BART_BASE, LED_BASE)


def test_an_explicit_mode_and_a_different_explicit_model_are_refused() -> None:
    """Two explicit choices that name different models: the run stops rather than quietly
    dropping one (item 32). summary_mode_precedence decides it when the user sets it."""
    cfg = _cfg(summary_mode_id="ml_small_authority", summary_model="pegasus-cnn")
    with pytest.raises(ProviderConfigError) as raised:
        _selected(cfg)
    assert "summary_mode_id" in str(raised.value)
    assert "summary_model" in str(raised.value)


def test_a_mode_left_at_its_default_is_not_a_second_choice() -> None:
    """Only a mode the user set can clash: an explicit model beside the default mode is refused by
    nothing, whatever the default mode's model is."""
    cfg = _cfg(summary_model="pegasus-cnn")
    assert "summary_mode_id" not in cfg.model_fields_set
    summarizer.refuse_a_second_model_choice(cfg, "summary_model", BART_BASE)
    summarizer.refuse_a_second_model_choice(cfg, "summary_reduce_model", LED_BASE)


def test_an_explicit_mode_precedence_still_wins_over_an_explicit_model() -> None:
    cfg = _cfg(summary_mode_precedence="mode", summary_model="pegasus-cnn")
    assert _selected(cfg) == (BART_BASE, LED_BASE)


@pytest.mark.parametrize(
    "kw, want",
    [
        ({}, "mode"),
        ({"summary_model": "pegasus-cnn"}, "config"),
        ({"summary_reduce_model": "long"}, "config"),
        ({"summary_model": "pegasus-cnn", "summary_mode_id": "ml_small_authority"}, "mode"),
        ({"summary_model": "pegasus-cnn", "summary_mode_precedence": "mode"}, "mode"),
        ({"summary_mode_precedence": "config"}, "config"),
    ],
)
def test_the_effective_precedence(kw: Dict[str, Any], want: str) -> None:
    assert summarizer.effective_mode_precedence(_cfg(**kw)) == want


def test_a_cfg_without_fields_set_keeps_its_precedence() -> None:
    class Plain:
        summary_mode_precedence = "mode"
        summary_model = "pegasus-cnn"

    assert summarizer.effective_mode_precedence(Plain()) == "mode"


def test_a_mock_cfg_keeps_its_precedence() -> None:
    # A MagicMock answers every attribute, and `in` with False: it is no Config.
    assert summarizer.effective_mode_precedence(MagicMock(summary_mode_precedence="mode")) == "mode"


def _map_num_beams(**kw: Any) -> Any:
    from podcast_scraper.summarization.factory import create_summarization_provider

    cfg = _cfg(generate_summaries=True, generate_metadata=True, auto_speakers=False, **kw)
    with (
        patch("podcast_scraper.providers.ml.ml_provider.summarizer.SummaryModel") as model,
        patch("podcast_scraper.providers.ml.ml_provider.summarizer.select_summary_model"),
        patch("podcast_scraper.providers.ml.ml_provider.summarizer.select_reduce_model"),
        patch(
            "podcast_scraper.providers.ml.ml_provider.summarizer.summarize_long_text",
            return_value="A summary.",
        ) as summarize,
    ):
        model.return_value = Mock(model_name=config.TEST_DEFAULT_SUMMARY_MODEL, device="cpu")
        provider = create_summarization_provider(cfg)
        provider.initialize()
        provider.summarize("A transcript.", params={})
    return summarize.call_args.kwargs["map_num_beams"]


def test_the_ml_provider_takes_the_explicit_models_params_over_the_default_mode() -> None:
    assert _map_num_beams(summary_model="bart-small", summary_map_params=MAP_PARAMS) == 7


def test_the_ml_provider_takes_an_explicit_modes_params() -> None:
    mode_beams = ModelRegistry.get_mode_configuration("ml_small_authority").map_params["num_beams"]
    assert mode_beams != 7
    got = _map_num_beams(
        summary_mode_id="ml_small_authority",
        summary_model="bart-small",
        summary_map_params=MAP_PARAMS,
    )
    assert got == mode_beams
