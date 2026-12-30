"""The label maps' cache token (``relational_view._groupings_token``): the catalog token, so a
re-cluster (a groupings publish bumps ``corpus_revision``) refreshes them."""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.server import catalog_cache, relational_view


def test_served_from_rows_the_token_is_the_catalog_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens = iter([11.0, 12.0])
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: next(tokens))
    assert relational_view._groupings_token() == 11.0
    assert relational_view._groupings_token() == 12.0
