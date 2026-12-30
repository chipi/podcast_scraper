"""``ensure_small``: the queue-row cover (``size=small``, at most 168 px), made and served as the
other downscales are (infra#184 item 2)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from podcast_scraper.server import artwork  # noqa: E402
from podcast_scraper.utils.corpus_artwork import CORPUS_ART_REL_PREFIX  # noqa: E402

pytestmark = [pytest.mark.unit]


def _original(root: Path) -> str:
    path = root / CORPUS_ART_REL_PREFIX / "sha256" / "ab" / "cd" / "abcd1234.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (600, 600), (200, 80, 40)).save(path, format="PNG")
    return str(path)


def test_the_small_cover_is_at_most_168_px(tmp_path: Path) -> None:
    original = _original(tmp_path)
    served, media_type = artwork.ensure_small(tmp_path, original)
    assert media_type == "image/jpeg"
    assert os.path.normpath(served).endswith(os.path.join("derived", "small", "abcd1234.jpg"))
    assert max(Image.open(served).size) <= 168


def test_without_a_small_cover_it_is_the_thumb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only corpus with no small cover yet (before the backfill) gets the thumb, the next
    size up, not the original."""
    original = _original(tmp_path)
    monkeypatch.setattr(artwork, "write_small", lambda root, abs_path: False)
    served, media_type = artwork.ensure_small(tmp_path, original)
    assert media_type == "image/jpeg"
    assert os.path.normpath(served).endswith(os.path.join("derived", "thumb", "abcd1234.jpg"))
    assert max(Image.open(served).size) <= 320
