"""A content type's prompt profile (Common #220): ``render_prompt`` and ``get_prompt_source`` try
``<profile>/<name>`` first and fall back to ``<name>``; with no profile the lookup is today's."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import pytest

from podcast_scraper.prompts import store

pytestmark = pytest.mark.unit

NAME = "test_profile_probe/gi/extract_v1"


@pytest.fixture
def prompt_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.delenv("PROMPT_DIR", raising=False)
    original = store.get_prompt_dir()
    store.set_prompt_dir(tmp_path)
    store.clear_cache()
    base = tmp_path / NAME
    base.parent.mkdir(parents=True)
    base.with_suffix(".j2").write_text("base {{ text }}\n", encoding="utf-8")
    written = tmp_path / "written" / NAME
    written.parent.mkdir(parents=True)
    written.with_suffix(".j2").write_text("written {{ text }}\n", encoding="utf-8")
    yield tmp_path
    store.set_prompt_dir(original)
    store.clear_cache()


def test_a_profiles_override_is_used_where_it_exists(prompt_dir: Path) -> None:
    assert store.render_prompt(NAME, "written", text="x") == "written x"
    assert store.get_prompt_source(NAME, profile="written") == "written {{ text }}\n"


def test_a_profile_with_no_override_falls_back_to_the_name(prompt_dir: Path) -> None:
    assert store.render_prompt(NAME, "spoken", text="x") == "base x"
    assert store.get_prompt_source(NAME, profile="spoken") == "base {{ text }}\n"


@pytest.mark.parametrize("profile", [None, ""])
def test_no_profile_is_todays_lookup(prompt_dir: Path, profile: Optional[str]) -> None:
    assert store.render_prompt(NAME, profile, text="x") == "base x"
    assert store.render_prompt(NAME, text="x") == "base x"
    assert store.get_prompt_source(NAME, profile=profile) == "base {{ text }}\n"
    assert store.get_prompt_source(NAME) == "base {{ text }}\n"


def test_the_metadata_names_and_hashes_the_template_used(prompt_dir: Path) -> None:
    written = store.get_prompt_metadata(NAME, profile="written")
    assert written["name"] == f"written/{NAME}"
    assert written["file"] == f"written/{NAME}.j2"
    assert written["sha256"] == store.hash_text("written {{ text }}\n")
    spoken = store.get_prompt_metadata(NAME, profile="spoken")
    assert spoken == store.get_prompt_metadata(NAME)


@pytest.mark.parametrize("profile", [None, ""])
def test_no_profile_is_todays_metadata(prompt_dir: Path, profile: Optional[str]) -> None:
    today = {"name": NAME, "file": f"{NAME}.j2", "sha256": store.hash_text("base {{ text }}\n")}
    assert store.get_prompt_metadata(NAME, profile=profile) == today
    assert store.get_prompt_metadata(NAME) == today
    assert store.get_prompt_metadata(NAME, {"a": 1}, profile=profile) == {
        **today,
        "params": {"a": 1},
    }


def test_a_profile_keyword_stays_a_template_parameter(prompt_dir: Path) -> None:
    # Template parameters come from config (summary_prompt_params): a key named profile must not
    # change which template a podcast gets.
    (prompt_dir / NAME).with_suffix(".j2").write_text("base {{ profile }}\n", encoding="utf-8")
    store.clear_cache()
    assert store.render_prompt(NAME, profile="written") == "base written"


def test_the_override_and_the_base_are_cached_apart(prompt_dir: Path) -> None:
    assert store.render_prompt(NAME, text="x") == "base x"
    assert store.render_prompt(NAME, "written", text="x") == "written x"
    assert store.render_prompt(NAME, text="x") == "base x"


def test_a_profile_that_escapes_the_prompt_dir_is_refused(prompt_dir: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        store.render_prompt(NAME, "..", text="x")


def test_a_missing_name_is_not_found_with_or_without_a_profile(prompt_dir: Path) -> None:
    with pytest.raises(store.PromptNotFoundError):
        store.render_prompt("test_profile_probe/none_v1", "written")
