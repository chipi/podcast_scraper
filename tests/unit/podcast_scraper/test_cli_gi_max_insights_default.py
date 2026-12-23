"""The CLI with no --gi-max-insights gets the Config default, not a second one (batch 4 item 81).

``cli._build_config`` filled in DEFAULT_SUMMARY_BULLETS_DOWNSTREAM_MAX (20) when the flag was unset,
so a bare CLI run capped insights at 20 while a config file, a profile and ``Config()`` all gave 50:
the "three doors, three answers" that ``test_registry_is_the_source_of_truth.py`` names.
"""

from __future__ import annotations

import pytest

from podcast_scraper import config
from podcast_scraper.cli import _build_config, parse_args

pytestmark = pytest.mark.unit

RSS = "https://example.com/feed.xml"


@pytest.fixture(autouse=True)
def _no_test_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    # conftest selects the test_default profile; these tests need the CLI with no profile at all.
    monkeypatch.delenv("PODCAST_SCRAPER_PROFILE", raising=False)


def _cli(*argv: str) -> config.Config:
    return _build_config(parse_args([RSS, *argv]))


def test_the_bare_cli_gets_the_config_default() -> None:
    assert _cli().gi_max_insights == config.Config(rss=RSS).gi_max_insights == 50


def test_the_bare_cli_leaves_gi_max_insights_unset() -> None:
    assert "gi_max_insights" not in _cli().model_fields_set


def test_the_flag_still_sets_it() -> None:
    cfg = _cli("--gi-max-insights", "7")
    assert cfg.gi_max_insights == 7
    assert "gi_max_insights" in cfg.model_fields_set


def test_the_help_names_the_config_default() -> None:
    parser_help = _help_text()
    assert "Default: 50" in parser_help
    assert "20 on the CLI path" not in parser_help


def _help_text() -> str:
    import contextlib
    import io

    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit):
        parse_args(["--help"])
    return " ".join(out.getvalue().split())
