"""The ``small`` cover (≤168 px, a 56 px queue row at 3x; infra#184 item 2) and the backfill that
writes the missing downscales of one kind for the covers already stored, the deploy-night step
``db artwork-downscales`` runs."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from podcast_scraper.db import cli_handlers
from podcast_scraper.server.artwork import artwork_url
from podcast_scraper.utils import corpus_artwork as ca

pytestmark = [pytest.mark.unit]


def _jpeg(size: int = 1000) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), "red").save(buf, format="JPEG")
    return buf.getvalue()


def _original(store: Path, name: str, body: bytes) -> Path:
    path = store / "sha256" / name[:2] / f"{name}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


@pytest.fixture(autouse=True)
def _no_assets_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PODCAST_ASSETS_ROOT", raising=False)


def test_small_is_screened_written_and_never_upscaled(tmp_path: Path) -> None:
    assert "small" in ca.DERIVED_ART_KINDS and ca.DERIVED_ART_MAX_PX["small"] == 168
    store = ca.art_store_dir(tmp_path)
    big = _original(store, "aa11", _jpeg(1000))
    tiny = _original(store, "bb22", _jpeg(100))
    for original in (big, tiny):
        assert ca.write_small(tmp_path, str(original))
    with Image.open(ca.derived_art_path(tmp_path, str(big), "small")) as im:
        assert max(im.size) == 168
    with Image.open(ca.derived_art_path(tmp_path, str(tiny), "small")) as im:
        assert max(im.size) == 100
    assert str(artwork_url("corpus-art/x.jpg", "small")).endswith("&size=small")


def test_a_dry_run_counts_and_writes_nothing_then_a_run_writes_only_the_missing(
    tmp_path: Path,
) -> None:
    store = ca.art_store_dir(tmp_path)
    done = _original(store, "aa11", _jpeg())
    missing = _original(store, "bb22", _jpeg())
    broken = _original(store, "cc33", b"not an image")
    assert ca.write_small(tmp_path, str(done))
    before = ca.derived_art_path(tmp_path, str(done), "small").stat().st_mtime_ns

    dry = ca.backfill_downscales(tmp_path, "small", dry_run=True)
    assert (dry.originals, dry.present, dry.to_write, dry.written) == (3, 1, 1, 0)
    assert dry.unreadable == [str(broken)]
    assert not ca.derived_art_path(tmp_path, str(missing), "small").exists()

    run = ca.backfill_downscales(tmp_path, "small", dry_run=False)
    assert (run.originals, run.present, run.written) == (3, 1, 1)
    assert run.unreadable == [str(broken)]
    assert ca.derived_art_path(tmp_path, str(missing), "small").is_file()
    assert ca.derived_art_path(tmp_path, str(done), "small").stat().st_mtime_ns == before
    assert not list(store.rglob("*.tmp"))

    again = ca.backfill_downscales(tmp_path, "small", dry_run=False)
    assert (again.present, again.written) == (2, 0)


def test_the_backfill_walks_the_assets_root_store_when_it_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus, assets = tmp_path / "corpus", tmp_path / "assets"
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(assets))
    store = ca.art_store_dir(corpus)
    assert store == assets / ca.ASSETS_ART_DIR
    _original(corpus / ca.CORPUS_ART_REL_PREFIX, "dd44", _jpeg())
    moved = _original(store, "ee55", _jpeg())
    counts = ca.backfill_downscales(corpus, "small", dry_run=False)
    assert (counts.originals, counts.written) == (1, 1)
    small = ca.derived_art_path(corpus, str(moved), "small")
    assert small.is_file() and assets in small.parents


def test_an_unknown_kind_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DERIVED_ART_KINDS"):
        ca.backfill_downscales(tmp_path, "large", dry_run=True)


def test_the_cli_prints_the_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _original(ca.art_store_dir(tmp_path), "aa11", _jpeg())
    args = cli_handlers.parse_db_argv(
        ["artwork-downscales", "--corpus", str(tmp_path), "--kind", "small", "--dry-run"]
    )
    assert cli_handlers.run_db_cli(args, ca.logger) == 0
    out = capsys.readouterr().out
    assert "originals 1, present 0, to write 1, unreadable 0" in out
