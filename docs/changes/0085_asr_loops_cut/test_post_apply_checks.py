"""The read-only post-check of 0085's §10 index step: the ids it reads from post_apply_checks.out,
and its verdict on each. No database.

    env PYTHONPATH=<public wt>/src:<this dir> python -m pytest test_post_apply_checks.py
"""

import hashlib
from pathlib import Path

import pytest
from post_apply_checks import check_listed, database_url, listed_from_out, public_key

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


def test_the_committed_outputs_name_no_chunk_by_its_raw_id():
    # A chunk id embeds the item's feed scope; the repo holds its sha256 instead.
    for name in ("post_apply_checks.out", "post_apply_checks_read_only_rhx.out"):
        assert "chunk:" not in (HERE / name).read_text(encoding="utf-8"), name
    listed = listed_from_out(HERE / "post_apply_checks.out")
    assert all(obj.startswith("sha256:") for _k, obj in listed[("stale", "transcript")])


def test_a_transcript_key_is_published_as_the_sha256_of_its_id():
    raw = ("transcript", "chunk:scope:3")
    assert public_key(raw) == (
        "transcript",
        "sha256:" + hashlib.sha256(b"chunk:scope:3").hexdigest(),
    )
    assert public_key(("insight", "insight:ab")) == ("insight", "insight:ab")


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


_URL = "postgresql://ro@db.invalid:5432/corpus"


def test_a_file_source_reads_the_url_from_the_file_it_names(tmp_path):
    secret = tmp_path / "ro_url"
    secret.write_text(_URL + "\n", encoding="utf-8")
    assert database_url(f"file:{secret}") == (_URL, None)


@pytest.mark.parametrize(
    "content, why",
    [
        ("", "want one line, found 0"),
        (_URL + "\n" + _URL + "\n", "want one line, found 2"),
        ("ro:secret-password\n", "its line is not a postgresql URL"),
    ],
)
def test_a_file_source_refuses_a_file_that_is_not_one_url_and_never_names_its_text(
    tmp_path, content, why
):
    secret = tmp_path / "ro_url"
    secret.write_text(content, encoding="utf-8")
    url, refused = database_url(f"file:{secret}")
    assert url is None and why in refused
    assert "secret-password" not in refused and "db.invalid" not in refused


def test_a_file_source_needs_an_absolute_path_to_a_file(tmp_path):
    assert "not absolute" in database_url("file:ro_url")[1]
    assert "no such file" in database_url(f"file:{tmp_path / 'absent'}")[1]
    assert "no such file" in database_url(f"file:{tmp_path}")[1]


def test_an_env_source_still_reads_the_variable_it_names(monkeypatch):
    monkeypatch.setenv("POST_CHECK_URL", _URL)
    assert database_url("env:POST_CHECK_URL") == (_URL, None)
    monkeypatch.delenv("POST_CHECK_URL")
    assert database_url("env:POST_CHECK_URL")[0] is None
    assert database_url("nothing")[0] is None
