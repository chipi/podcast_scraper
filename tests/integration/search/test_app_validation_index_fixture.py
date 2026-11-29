"""The shared fixture index builds from the corpus rows.

No public test requested ``app_validation_search_index`` after #2681 made ``index-two-tier`` refuse
without a pipeline URL, so the fixture's build failed only in Player's suite (95 errors at
4f0e4c9ae, 2026-11-29). This test is its public consumer.
"""

from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration]


def test_the_fixture_index_is_built(app_validation_search_index: Path) -> None:
    search = app_validation_search_index / "search"
    assert (search / "lance_index").is_dir()
    assert (search / "metadata.json").is_file()
