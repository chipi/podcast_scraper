"""The read-only post-check of 0085's §10 index step: the ids it reads from post_apply_checks.out,
and its verdict on each. No database.

    env PYTHONPATH=<public wt>/src:<this dir> python -m pytest test_post_apply_checks.py
"""

from pathlib import Path

import pytest
from post_apply_checks import check_listed, listed_from_out

HERE = Path(__file__).parent


def test_the_committed_output_lists_0085s_own_rows():
    listed = listed_from_out(HERE / "post_apply_checks.out")
    by = {(cls, kind): len(keys) for (cls, kind), keys in listed.items()}
    assert by == {
        ("stale", "transcript"): 259,
        ("orphaned", "transcript"): 16,
        ("orphaned", "insight"): 2,
        ("orphaned", "quote"): 7,
    }
    assert ("insight", "insight:1595804c96e8b666") in listed[("orphaned", "insight")]


def test_a_reader_rejects_an_output_with_no_listed_rows(tmp_path):
    out = tmp_path / "empty.out"
    out.write_text("build settings: {}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        listed_from_out(out)


LISTED = {
    ("stale", "transcript"): [("transcript", "c1"), ("transcript", "c2")],
    ("orphaned", "insight"): [("insight", "i1")],
}


def test_after_the_index_step_every_listed_row_is_resolved():
    docs = {("transcript", "c1"): "h1", ("transcript", "c2"): "h2"}
    stored = {("transcript", "c1"): "h1", ("transcript", "c2"): "h2"}
    verdict = check_listed(docs, stored, LISTED)
    assert verdict["ok"] is True
    assert verdict["failures"] == {}


def test_a_listed_stale_row_whose_vector_was_not_redone_fails():
    docs = {("transcript", "c1"): "h1-new", ("transcript", "c2"): "h2"}
    stored = {("transcript", "c1"): "h1-old", ("transcript", "c2"): "h2"}
    verdict = check_listed(docs, stored, LISTED)
    assert verdict["ok"] is False
    assert verdict["failures"] == {("stale", "transcript", "still stale"): ["c1"]}


def test_a_listed_stale_row_with_no_vector_or_no_document_fails():
    docs = {("transcript", "c1"): "h1"}
    stored = {("transcript", "c2"): "h2"}
    verdict = check_listed(docs, stored, LISTED)
    assert verdict["failures"] == {
        ("stale", "transcript", "no vector"): ["c1"],
        ("stale", "transcript", "no document"): ["c2"],
    }


def test_a_listed_orphan_still_stored_fails():
    docs = {("transcript", "c1"): "h1", ("transcript", "c2"): "h2"}
    stored = {("transcript", "c1"): "h1", ("transcript", "c2"): "h2", ("insight", "i1"): "x"}
    verdict = check_listed(docs, stored, LISTED)
    assert verdict["failures"] == {("orphaned", "insight", "still stored"): ["i1"]}
