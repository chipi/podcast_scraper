"""``search.rows_source`` returns the file build's ``(doc_id, text)`` from rows, in order.

The per-episode fingerprint hashes ``(doc_id, text)``, so each case imports a small corpus with
``import_corpus``, runs the file build's ``_collect_docs_for_episode`` on the same files and
``episode_docs_from_rows`` on the rows, and compares the kinds the public repo owns. The last cases
do the same over the checked-in fixture corpus.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items
from podcast_scraper.publishers import Registry
from podcast_scraper.search.corpus_scope import episode_root_from_metadata_path
from podcast_scraper.search.indexer import _collect_docs_for_episode
from podcast_scraper.search.rows_source import episode_docs_from_rows
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

pytestmark = pytest.mark.unit

_REGISTRY = Registry(publishers=())
_RUN = "run_20261101-000000"
_TARGET, _OVERLAP = 12, 3

#: The doc types the rows source owns; the extension's hooks make the others.
_OWNED = {
    "kg_topic",
    "kg_entity",
    "episode_title",
    "episode_description",
    "summary_short",
    "summary",
    "transcript",
}

_SENTENCES = [
    "Welcome back to the show, today we talk about trails and drainage.",
    "Water is the enemy of every trail, so the first job is to move it off.",
    "A grade reversal sheds water before it can build up speed and cut a rut.",
    "Bench cuts keep the tread flat on a steep side slope through the winter.",
    "Thanks for listening, see you next week with another conversation.",
]


def _transcript(n: int = 3) -> str:
    return "\n".join(_SENTENCES * n) + "\n"


def _segments(body: str) -> list[dict[str, Any]]:
    out, clock = [], 0.0
    for line in body.splitlines():
        out.append({"start": clock, "end": clock + 2.5, "text": line})
        clock += 2.5
    return out


def _kg(item_id: str, nodes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": "3.0",
        "item_id": item_id,
        "content_type": "podcast_episode",
        "nodes": [
            {"id": f"episode:{item_id}", "type": "ContentItem", "properties": {"title": "One"}},
            {"id": "podcast:show", "type": "Source", "properties": {"title": "A show"}},
            *nodes,
        ],
        "edges": [
            {"type": "MENTIONS", "from": n["id"], "to": f"episode:{item_id}", "properties": {}}
            for n in nodes
        ],
    }


def _write(
    root: Path,
    base: str,
    doc: dict[str, Any],
    *,
    body: Optional[str] = None,
    adfree: Optional[str] = None,
    kg: Optional[dict[str, Any]] = None,
    with_segments: bool = True,
) -> None:
    run_dir = root / "feeds" / "rss_example" / _RUN
    (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
    (run_dir / "transcripts").mkdir(exist_ok=True)
    if body is not None:
        doc.setdefault("content", {})["transcript_file_path"] = f"transcripts/{base}.txt"
        (run_dir / "transcripts" / f"{base}.txt").write_text(body, encoding="utf-8")
        if with_segments:
            (run_dir / "transcripts" / f"{base}.segments.json").write_text(
                json.dumps(_segments(body)), encoding="utf-8"
            )
    if adfree is not None:
        (run_dir / "transcripts" / f"{base}.adfree.txt").write_text(adfree, encoding="utf-8")
        if with_segments:
            (run_dir / "transcripts" / f"{base}.adfree.segments.json").write_text(
                json.dumps(_segments(adfree)), encoding="utf-8"
            )
    (run_dir / "metadata" / f"{base}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    if kg is not None:
        (run_dir / "metadata" / f"{base}.kg.json").write_text(json.dumps(kg), encoding="utf-8")


def _owned(rows: list[Any]) -> list[Any]:
    return [r for r in rows if r[2].get("doc_type") in _OWNED]


def _pair(rows: list[Any]) -> list[tuple[str, str]]:
    return [(doc_id, text) for doc_id, text, _ in rows]


def _both(conn: Connection, root: Path) -> tuple[int, int, list[Any], list[Any]]:  # noqa: F811
    """Every podcast episode under ``root``'s ``feeds/``: the file build's owned rows and the rows
    source's, in the order of the metadata files; returns the episode count too. The importer must
    refuse no podcast episode."""
    report = import_corpus(conn, root, registry=_REGISTRY)
    assert [r for r in report.refused if r[0].startswith("feeds/")] == []
    from_files: list[Any] = []
    from_rows: list[Any] = []
    episodes = 0
    for path in sorted(root.glob("feeds/*/*/metadata/*.metadata.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        item_id = conn.execute(
            select(content_items.c.item_id).where(
                content_items.c.natural_id == doc["episode"]["episode_id"]
            )
        ).scalar_one()
        files = _collect_docs_for_episode(
            episode_root_from_metadata_path(path),
            path,
            doc,
            target_tokens=_TARGET,
            overlap_tokens=_OVERLAP,
            metadata_relative_path=path.relative_to(root).as_posix(),
        )
        rows = episode_docs_from_rows(conn, item_id, target_tokens=_TARGET, overlap_tokens=_OVERLAP)
        assert _pair(_owned(files)) == _pair(rows), path.name
        from_files.extend(_owned(files))
        from_rows.extend(rows)
        episodes += 1
    return episodes, len(from_rows), from_files, from_rows


def _full_doc(**episode: Any) -> dict[str, Any]:
    doc = _episode(description="  The publisher's blurb.  ", **episode)
    doc["summary"] = {
        "title": "A lede",
        "short_summary": "  A short summary of the episode.  ",
        "bullets": ["First point.", " Second point. "],
    }
    return doc


def test_a_full_episode_has_the_same_documents_from_rows(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    kg = _kg(
        "ep-1",
        [
            {"id": "topic:trails", "type": "Topic", "properties": {"label": "Trails"}},
            {
                "id": "person:ann",
                "type": "Person",
                "properties": {"name": "Ann", "description": "A trail builder."},
            },
            {
                "id": "topic:drainage",
                "type": "Topic",
                "properties": {"label": "Drainage", "description": "Moving water off a trail."},
            },
            {
                "id": "org:imba",
                "type": "Organization",
                "properties": {"name": "IMBA", "label": "International Mountain Bicycling"},
            },
            {"id": "object:axe", "type": "Object", "properties": {"label": "Pulaski"}},
        ],
    )
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript(), kg=kg)
    episodes, count, files, rows = _both(conn, tmp_path)
    kinds = [meta["doc_type"] for _, _, meta in rows]
    assert episodes == 1
    # KG rows first and in the file's node order, then the episode rows, then the chunks.
    assert kinds[:5] == ["kg_topic", "kg_entity", "kg_topic", "kg_entity", "kg_entity"]
    assert kinds[5:9] == ["episode_title", "episode_description", "summary_short", "summary"]
    assert kinds.count("transcript") > 2
    assert count == len(files)
    conn.rollback()


def test_the_meta_the_build_reads_matches_apart_from_publish_date_and_times(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    kg = _kg("ep-1", [{"id": "person:ann", "type": "Person", "properties": {"name": "Ann"}}])
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript(), kg=kg)
    _, _, files, rows = _both(conn, tmp_path)
    for (_, _, file_meta), (_, _, row_meta) in zip(files, rows):
        assert set(file_meta) - {"timestamp_start_ms", "timestamp_end_ms"} <= set(row_meta)
        for key in set(file_meta) - {"publish_date", "timestamp_start_ms", "timestamp_end_ms"}:
            assert file_meta[key] == row_meta[key], key
    conn.rollback()


def test_the_chunks_are_timed_from_the_segments(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Times are not fingerprinted and not equal: the file build places a segment by cumulative
    text length (``transcript_spans``), a row by its true place in the body."""
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript())
    _, _, files, rows = _both(conn, tmp_path)
    for found in (files, rows):
        starts = [m["timestamp_start_ms"] for _, _, m in found if m["doc_type"] == "transcript"]
        assert starts[0] == 0 and None not in starts
        assert starts == sorted(starts)
    conn.rollback()


def test_an_ad_free_body_beside_the_raw_one_is_the_one_chunked(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    adfree = "\n".join(_SENTENCES[1:4] * 3) + "\n"
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript(), adfree=adfree)
    _, _, files, rows = _both(conn, tmp_path)
    chunked = "".join(text for _, text, m in rows if m["doc_type"] == "transcript")
    assert _SENTENCES[0] not in chunked
    assert _SENTENCES[1] in chunked
    conn.rollback()


def test_an_episode_with_no_summary_and_no_description_has_neither(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "0001 - One", _episode(), body=_transcript())
    _, _, _, rows = _both(conn, tmp_path)
    kinds = {meta["doc_type"] for _, _, meta in rows}
    assert kinds == {"episode_title", "transcript"}
    conn.rollback()


def test_an_episode_with_no_title_has_no_title_row(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    doc = _full_doc()
    del doc["episode"]["title"]
    _write(tmp_path, "0001 - One", doc, body=_transcript())
    _, _, _, rows = _both(conn, tmp_path)
    assert "episode_title" not in {meta["doc_type"] for _, _, meta in rows}
    conn.rollback()


def test_an_episode_with_no_transcript_and_no_kg_has_only_its_metadata(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "0001 - One", _full_doc())
    _, _, _, rows = _both(conn, tmp_path)
    assert {meta["doc_type"] for _, _, meta in rows} == {
        "episode_title",
        "episode_description",
        "summary_short",
        "summary",
    }
    conn.rollback()


def test_a_transcript_without_segments_is_chunked_the_same(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript(), with_segments=False)
    _, _, files, rows = _both(conn, tmp_path)
    assert all(m["timestamp_start_ms"] is None for _, _, m in rows if m["doc_type"] == "transcript")
    assert all(
        m["timestamp_start_ms"] is None for _, _, m in files if m["doc_type"] == "transcript"
    )
    conn.rollback()


def test_an_unknown_item_has_no_documents(conn: Connection) -> None:  # noqa: F811
    assert episode_docs_from_rows(conn, -1, target_tokens=_TARGET, overlap_tokens=_OVERLAP) == []
    conn.rollback()


_FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "app-validation-corpus" / "v3"


def test_the_fixture_corpus_has_the_same_documents_from_rows_for_every_episode(
    conn: Connection,  # noqa: F811
) -> None:
    episodes, count, files, rows = _both(conn, _FIXTURE)
    assert episodes == len(list(_FIXTURE.glob("feeds/*/*/metadata/*.metadata.json")))
    assert episodes > 0 and count == len(files) > 0
    conn.rollback()
