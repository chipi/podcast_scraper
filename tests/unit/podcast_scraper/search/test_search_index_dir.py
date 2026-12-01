"""The search index's place is one setting, ``PODCAST_SEARCH_INDEX_DIR``, read only by
``hybrid_search.lance_index_dir`` (plan row 14): the index can live outside the corpus dir, and
every reader and writer of the LanceDB index finds it there."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from podcast_scraper.search.hybrid_search import lance_index_dir, SEARCH_INDEX_DIR_ENV

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[4] / "src"
#: The index's spelled path: a "lance_index" path segment in a string literal.
SPELLED = re.compile(r"""["'/]lance_index["'/]|["']search/lance_index["']""")


def test_the_index_is_under_the_corpus_unless_the_setting_places_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(SEARCH_INDEX_DIR_ENV, raising=False)
    assert lance_index_dir(tmp_path) == tmp_path / "search" / "lance_index"
    elsewhere = tmp_path / "indexes" / "lance"
    monkeypatch.setenv(SEARCH_INDEX_DIR_ENV, str(elsewhere))
    assert lance_index_dir(tmp_path / "corpus") == elsewhere
    monkeypatch.setenv(SEARCH_INDEX_DIR_ENV, "  ")
    assert lance_index_dir(tmp_path) == tmp_path / "search" / "lance_index"


def test_a_relative_setting_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SEARCH_INDEX_DIR_ENV, "relative/index")
    with pytest.raises(ValueError, match=SEARCH_INDEX_DIR_ENV):
        lance_index_dir(Path("/corpus"))


def test_no_other_source_file_spells_the_index_path() -> None:
    """Every LanceDB index use goes through lance_index_dir; the migrations keep their own
    (their inputs are fixed by their records)."""
    spelled = [
        f"{path.relative_to(SRC)}:{n}"
        for path in sorted(SRC.rglob("*.py"))
        if "upgrade/migrations" not in path.as_posix() and path.name != "hybrid_search.py"
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if SPELLED.search(line)
    ]
    assert spelled == []


def test_the_withdrawal_and_the_status_find_the_placed_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.language_withdrawal import plan_withdrawal
    from podcast_scraper.workflow.corpus_operations import collect_corpus_status

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    index = tmp_path / "index"
    index.mkdir()
    monkeypatch.setenv(SEARCH_INDEX_DIR_ENV, str(index))
    # Not "en": English is refused before the index is looked at.
    assert plan_withdrawal(corpus, "es").index_present is True
    assert collect_corpus_status(str(corpus))["search_index_present"] is True
    index.rmdir()
    (corpus / "search" / "lance_index").mkdir(parents=True)
    assert plan_withdrawal(corpus, "es").index_present is False
    assert collect_corpus_status(str(corpus))["search_index_present"] is False


def test_a_placed_index_is_searched_with_no_corpus_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served from rows there is no corpus dir: a placed index is still the one searched, and a
    placed index that is missing is no index (the caller reports ``no_index``)."""
    from podcast_scraper.search.hybrid_search import _searchable_index_dir
    from podcast_scraper.utils.corpus_episode_paths import corpus_search_parent_hint

    missing_corpus = tmp_path / "no-corpus-here"
    index = tmp_path / "index"
    monkeypatch.setenv(SEARCH_INDEX_DIR_ENV, str(index))
    assert _searchable_index_dir(missing_corpus) is None
    index.mkdir()
    assert _searchable_index_dir(missing_corpus) == index
    assert not missing_corpus.exists()
    # Beside the corpus, the corpus dir must exist and hold it.
    monkeypatch.delenv(SEARCH_INDEX_DIR_ENV)
    assert _searchable_index_dir(missing_corpus) is None
    beside = tmp_path / "corpus" / "search" / "lance_index"
    beside.mkdir(parents=True)
    assert _searchable_index_dir(tmp_path / "corpus") == beside
    # A placed index has no parent corpus to suggest.
    monkeypatch.setenv(SEARCH_INDEX_DIR_ENV, str(index))
    assert corpus_search_parent_hint(tmp_path / "corpus" / "search") == []
