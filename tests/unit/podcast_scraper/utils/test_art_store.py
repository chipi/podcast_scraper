"""The art store the readers serve: the corpus's, or the assets root's once the setting is set
(``utils.corpus_artwork``, plan row 14)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from podcast_scraper.utils.corpus_artwork import (
    _derived_path,
    art_file,
    art_ref,
    art_store_dir,
    DERIVED_ART_KINDS,
    derived_art_path,
    medium_path,
    thumbnail_path,
)

pytestmark = [pytest.mark.unit]

REF = ".podcast_scraper/corpus-art/sha256/ab/cd/" + "a" * 64 + ".jpg"


def test_the_store_is_the_corpus_s_unless_the_assets_root_places_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PODCAST_ASSETS_ROOT", raising=False)
    assert art_store_dir(tmp_path) == tmp_path / ".podcast_scraper" / "corpus-art"
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(tmp_path / "assets"))
    assert art_store_dir(tmp_path / "corpus") == tmp_path / "assets" / "corpus-art"
    assert art_file(tmp_path / "corpus", REF) == str(
        (tmp_path / "assets" / "corpus-art" / REF.split("corpus-art/", 1)[1]).resolve()
    )


@pytest.mark.parametrize(
    "ref",
    [
        ".podcast_scraper/corpus-art",
        ".podcast_scraper/corpus-art/../secret.txt",
        ".podcast_scraper/corpus-artwork/x.jpg",
        "feeds/x/metadata/a.metadata.json",
        "",
    ],
)
def test_a_ref_outside_the_store_names_no_file(
    ref: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PODCAST_ASSETS_ROOT", raising=False)
    assert art_file(tmp_path, ref) is None


def test_a_symlink_in_the_store_that_leaves_it_names_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(tmp_path / "assets"))
    outside = tmp_path / "host-secret.jpg"
    outside.write_bytes(b"not art")
    link = tmp_path / "assets" / "corpus-art" / REF.split("corpus-art/", 1)[1]
    link.parent.mkdir(parents=True)
    os.symlink(outside, link)
    assert art_file(tmp_path / "corpus", REF) is None


def test_an_asset_path_in_the_art_store_is_its_url_ref() -> None:
    assert (
        art_ref("corpus-art/sha256/ab/cd/x.jpg") == ".podcast_scraper/corpus-art/sha256/ab/cd/x.jpg"
    )
    assert art_ref("person_images/ann.png") is None
    assert art_ref(None) is None and art_ref("") is None


def test_every_downscale_is_a_kind_in_the_one_list(tmp_path: Path) -> None:
    """A reader that screens art (Player's guard, the binary route's review screen) reads
    ``DERIVED_ART_KINDS`` instead of scanning call sites (database, 2026-12-13)."""
    original = str(art_store_dir(tmp_path) / "sha256" / "ab" / "cd" / "abcd.png")
    assert DERIVED_ART_KINDS == ("thumb", "medium", "small")
    assert thumbnail_path(tmp_path, original) == _derived_path(tmp_path, original, "thumb")
    assert derived_art_path(tmp_path, original, "small") == _derived_path(
        tmp_path, original, "small"
    )
    assert medium_path(tmp_path, original) == _derived_path(tmp_path, original, "medium")
    for kind in DERIVED_ART_KINDS:
        assert _derived_path(tmp_path, original, kind).parent.name == kind


@pytest.mark.parametrize("kind", ["large", "", "../thumb", "Thumb"])
def test_a_downscale_kind_not_in_the_list_is_refused(tmp_path: Path, kind: str) -> None:
    original = str(art_store_dir(tmp_path) / "sha256" / "ab" / "cd" / "abcd.png")
    with pytest.raises(ValueError, match="DERIVED_ART_KINDS"):
        _derived_path(tmp_path, original, kind)
