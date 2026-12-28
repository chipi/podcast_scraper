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
from unittest.mock import patch

import pytest
from sqlalchemy import insert, select
from sqlalchemy.engine import Connection

from podcast_scraper import builtin_stage_hooks, stage_hooks
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items, documents, insights, segments
from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.publishers import Registry
from podcast_scraper.search.corpus_scope import episode_root_from_metadata_path
from podcast_scraper.search.indexer import _collect_docs_for_episode
from podcast_scraper.search.rows_source import (
    _body_and_times,
    episode_docs_from_rows,
    item_docs_from_rows,
)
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
    body_bytes: Optional[bytes] = None,
    path_in_metadata: bool = True,
    adfree: Optional[str] = None,
    kg: Optional[dict[str, Any]] = None,
    with_segments: bool = True,
) -> None:
    run_dir = root / "feeds" / "rss_example" / _RUN
    (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
    (run_dir / "transcripts").mkdir(exist_ok=True)
    if body_bytes is not None:
        body = body_bytes.decode("utf-8")
    if body is not None:
        if path_in_metadata:
            doc.setdefault("content", {})["transcript_file_path"] = f"transcripts/{base}.txt"
        written = body_bytes if body_bytes is not None else body.encode("utf-8")
        (run_dir / "transcripts" / f"{base}.txt").write_bytes(written)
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


def _both(
    conn: Connection, root: Path, *, parity: bool = True  # noqa: F811
) -> tuple[int, int, list[Any], list[Any]]:
    """Halcyon Report episode under ``root``'s ``feeds/``: the file build's owned rows and the rows
    source's, in the order of the metadata files; returns the episode count too. The importer must
    refuse no podcast episode. ``parity`` asserts each episode's (doc_id, text) are equal; a
    test of a case where the rows' rule differs from the file build passes it False."""
    report = import_corpus(conn, root, registry=_REGISTRY, unlisted="review")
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
        if parity:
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


def _lines(body: str) -> list[tuple[str, Optional[int], Optional[int]]]:
    return [(line, None, None) for line in body.splitlines(keepends=True)]


def _version(
    conn: Connection,  # noqa: F811
    item_id: int,
    version: int,
    supersedes: int,
    cuts: list[tuple[str, Optional[int], Optional[int]]],
) -> int:
    """A new ``raw`` transcript version of the item superseding ``supersedes``, cut as given."""
    document_id = int(
        conn.execute(
            insert(documents)
            .values(
                item_id=item_id,
                kind="transcript",
                variant="raw",
                version=version,
                supersedes_id=supersedes,
                change_kind="retranscribed",
            )
            .returning(documents.c.document_id)
        ).scalar_one()
    )
    conn.execute(
        insert(segments),
        [
            {
                "item_id": item_id,
                "document_id": document_id,
                "seq": n,
                "text": text,
                "start_ms": start_ms,
                "end_ms": end_ms,
            }
            for n, (text, start_ms, end_ms) in enumerate(cuts)
        ],
    )
    return document_id


def test_the_chunked_document_is_the_one_nothing_supersedes_not_the_highest_version(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Database, 2026-11-29: the served document is the end of the supersedes chain. Here version
    2 supersedes version 3, which supersedes the imported version 1, so the highest version is
    not the served one."""
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript())
    item_id = _imported_item(conn, tmp_path)
    first = conn.execute(
        select(documents.c.document_id).where(documents.c.item_id == item_id)
    ).scalar_one()

    stale = "A superseded body that must not be indexed, sentence one.\n" * 6
    served = "The served body of the chain's end, the one search must hold.\n" * 6
    _version(conn, item_id, 2, _version(conn, item_id, 3, first, _lines(stale)), _lines(served))
    rows = episode_docs_from_rows(conn, item_id, target_tokens=_TARGET, overlap_tokens=_OVERLAP)
    chunked = "".join(t for _, t, m in rows if m["doc_type"] == "transcript")
    assert "the one search must hold" in chunked
    assert "must not be indexed" not in chunked and _SENTENCES[0] not in chunked
    conn.rollback()


def test_a_cr_ending_one_segment_and_a_lf_starting_the_next_shift_no_time_span(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The joined body reads ``\\r\\n`` as one newline; each segment's time span must index the
    joined body, so the second segment's span starts at its own text, not one char after it."""
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript())
    item_id = _imported_item(conn, tmp_path)
    first = conn.execute(
        select(documents.c.document_id).where(documents.c.item_id == item_id)
    ).scalar_one()
    document_id = _version(
        conn,
        item_id,
        2,
        first,
        [
            ("Hello there.\r", 0, 1000),
            ("\nSecond line here.", 1000, 2000),
            ("  Third part.\n", 2000, 3000),
        ],
    )
    body, times = _body_and_times(conn, item_id, document_id)
    assert body == "Hello there.\nSecond line here.  Third part.\n"
    assert times is not None
    assert [body[t["char_start"] : t["char_end"]] for t in times] == [
        "Hello there.",
        "Second line here.",
        "Third part.",
    ]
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


_SPANISH = "".join(
    f"Bienvenidos al programa, hoy hablamos de senderos, frase {n}.\n" for n in range(12)
)


def _transcript_rows(rows: list[Any]) -> list[dict[str, Any]]:
    return [m for _, _, m in rows if m["doc_type"] == "transcript"]


def test_a_translated_episode_chunks_its_english_render_and_its_source_layer(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    base = "0001 - One"
    _write(tmp_path, base, _full_doc(language="es"), body=_transcript())
    transcripts = tmp_path / "feeds" / "rss_example" / _RUN / "transcripts"
    (transcripts / f"{base}.es.txt").write_text(_SPANISH, encoding="utf-8")
    (transcripts / f"{base}.translation.json").write_text(
        json.dumps({"status": "translated", "units": [{"unit_id": "t0000.u01"}]}), encoding="utf-8"
    )
    _, _, _, rows = _both(conn, tmp_path)
    layers = {(m["language"], m.get("index_layer")) for m in _transcript_rows(rows)}
    assert layers == {("en", None), ("es", "source")}
    conn.rollback()


def test_a_translated_episode_is_found_by_its_english_and_its_original_title_and_description(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """#2776: the served title and description are English; the source's are indexed beside them
    as rows of the same kind, so a search in the original language still finds the episode."""
    base = "0001 - One"
    doc = _full_doc(language="es", title="Senderos que duran")
    doc["episode"]["description"] = "La reseña del editor."
    _write(tmp_path, base, doc, body=_transcript())
    transcripts = tmp_path / "feeds" / "rss_example" / _RUN / "transcripts"
    (transcripts / f"{base}.es.txt").write_text(_SPANISH, encoding="utf-8")
    # A ledger whose swap happened: units, status translated.
    english = {
        "status": "translated",
        "units": [{"unit_id": "t0000.u01"}],
        "title_en": "Trails that last.",
        "description_en": "The publisher's review.",
    }
    (transcripts / f"{base}.translation.json").write_text(json.dumps(english), encoding="utf-8")
    _, _, _, rows = _both(conn, tmp_path)
    found = {
        (m["doc_type"], m["matched_field"]): text
        for _, text, m in rows
        if m["doc_type"] in {"episode_title", "episode_description"}
    }
    assert found == {
        ("episode_title", "title"): "Trails that last",
        ("episode_title", "title_original"): "Senderos que duran",
        ("episode_description", "description"): "The publisher's review.",
        ("episode_description", "description_original"): "La reseña del editor.",
    }
    conn.rollback()


def test_an_english_episode_has_no_original_rows(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript())
    _, _, _, rows = _both(conn, tmp_path)
    assert not [m for _, _, m in rows if str(m.get("matched_field")).endswith("_original")]
    conn.rollback()


def test_an_untranslated_episode_in_another_language_chunks_its_one_body_in_that_language(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Its body is the ``raw`` document (``corpus_documents.file_variant``): the analysis layer,
    in Spanish, with no source layer, as the file build indexes it."""
    _write(tmp_path, "0001 - One", _full_doc(language="es"), body=_SPANISH)
    _, _, _, rows = _both(conn, tmp_path)
    chunks = _transcript_rows(rows)
    assert chunks
    assert {(m["language"], m.get("index_layer")) for m in chunks} == {("es", None)}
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


@pytest.mark.parametrize("newline", ["\r\n", "\r"])
def test_a_transcript_with_windows_or_mac_line_endings_is_chunked_the_same(
    conn: Connection, tmp_path: Path, newline: str  # noqa: F811
) -> None:
    body = _transcript().replace("\n", newline)
    _write(tmp_path, "0001 - One", _full_doc(), body_bytes=body.encode("utf-8"))
    _, _, files, rows = _both(conn, tmp_path)
    chunks = [text for _, text, m in rows if m["doc_type"] == "transcript"]
    assert chunks and not any("\r" in text for text in chunks)
    assert [t for _, t, m in files if m["doc_type"] == "transcript"] == chunks
    conn.rollback()


def test_a_bullet_that_is_empty_or_not_text_is_dropped_and_the_rest_keep_their_order(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The rows' rule: a bullet's id is its position among the kept bullets
    (``summary_bullets``). The file build numbered by position in ``summary.bullets``, so with a
    dropped bullet the ids differ from it; harness-20261128 has 0 such episodes among its 4,126
    podcast metadata files, so no stored fingerprint changes."""
    doc = _full_doc()
    doc["summary"]["bullets"] = ["A", "", 7, None, " C "]
    _write(tmp_path, "0001 - One", doc)
    _, _, files, rows = _both(conn, tmp_path, parity=False)

    def bullets(found: Any) -> list[tuple[str, str]]:
        return [
            (doc_id.rsplit(":", 1)[1], text)
            for doc_id, text, m in found
            if m.get("matched_field") == "summary_bullet"
        ]

    assert bullets(rows) == [("0", "A"), ("1", "C")]
    assert bullets(files) == [("0", "A"), ("4", "C")]
    conn.rollback()


def test_an_episode_whose_only_title_is_top_level_is_titled_by_it(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The rows' rule: the item's title is its title row, wherever the metadata held it. The file
    build read ``episode.title`` only and emitted none; harness-20261128 has 0 such podcast
    episodes."""
    doc = _full_doc()
    del doc["episode"]["title"]
    doc["title"] = "A top-level title"
    _write(tmp_path, "0001 - One", doc)
    _, _, files, rows = _both(conn, tmp_path, parity=False)
    assert [t for _, t, m in rows if m["doc_type"] == "episode_title"] == ["A top-level title"]
    assert "episode_title" not in {meta["doc_type"] for _, _, meta in files}
    conn.rollback()


def test_a_transcript_the_metadata_does_not_name_is_chunked_from_its_document(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The rows' rule: an item's served transcript document is chunked. The file build chunked only
    a transcript ``content.transcript_file_path`` named; harness-20261128 has 0 podcast episodes
    without one."""
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript(), path_in_metadata=False)
    _, _, files, rows = _both(conn, tmp_path, parity=False)
    assert "transcript" in {meta["doc_type"] for _, _, meta in rows}
    assert "transcript" not in {meta["doc_type"] for _, _, meta in files}
    conn.rollback()


def _insight_hook(rows: list[Any]) -> Any:
    def hook(conn_: Any, item_id: int, **context: Any) -> list[Any]:
        rows.append((item_id, context))
        return [
            (
                f"insight:{context['scope_tag']}:{nid}",
                f"Claim {nid}.",
                {"doc_type": "insight", "episode_id": context["episode_id"], "source_id": nid},
            )
            for nid in ("insight:a", "insight:b", "insight:c")
        ]

    return hook


def _imported_item(conn: Connection, root: Path) -> int:  # noqa: F811
    import_corpus(conn, root, registry=_REGISTRY, unlisted="review")
    return int(conn.execute(select(content_items.c.item_id)).scalar_one())


def _add_insight(db: Connection, item_id: int, natural_id: str, confidence: Any) -> None:
    document_id = db.execute(
        select(documents.c.document_id).where(documents.c.item_id == item_id)
    ).scalar_one()
    db.execute(
        insert(insights).values(
            natural_id=natural_id,
            item_id=item_id,
            document_id=document_id,
            insight_type="claim",
            rank=0,
            routing_tag="surface",
            text_origin="authored",
            text="A claim.",
            grounding_confidence=confidence,
        )
    )


def test_the_full_documents_put_the_extensions_rows_first_with_grounding_confidence(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript())
    item_id = _imported_item(conn, tmp_path)
    _add_insight(conn, item_id, "insight:a", 0.75)
    _add_insight(conn, item_id, "insight:b", None)
    calls: list[Any] = []
    owner = Extension(
        name="x",
        pipeline_hooks=stage_hooks.PipelineHooks(
            name="x", index_rows_from_rows=(_insight_hook(calls),)
        ),
    )
    with (
        patch.object(builtin_stage_hooks, "BUILTIN", stage_hooks.PipelineHooks(name="b")),
        use_extensions([owner]),
    ):
        full = item_docs_from_rows(conn, item_id, target_tokens=_TARGET, overlap_tokens=_OVERLAP)
        own = episode_docs_from_rows(conn, item_id, target_tokens=_TARGET, overlap_tokens=_OVERLAP)
    kinds = [m["doc_type"] for _, _, m in full]
    assert kinds[:3] == ["insight"] * 3 and kinds[3:] == [m["doc_type"] for _, _, m in own]
    assert _pair(full[3:]) == _pair(own)
    by_source = {m["source_id"]: m for _, _, m in full[:3]}
    assert by_source["insight:a"]["grounding_confidence"] == 0.75
    assert "grounding_confidence" not in by_source["insight:b"]
    assert "grounding_confidence" not in by_source["insight:c"]
    assert all(m["source_metadata_relative_path"] for _, _, m in full)
    assert all(
        m["episode_title"] == "An episode" and m["feed_title"] == "A show" for _, _, m in full
    )
    assert calls[0][0] == item_id and calls[0][1]["raw_feed_id"] == _episode()["feed"]["feed_id"]
    conn.rollback()


def test_the_full_documents_without_an_owner_are_the_public_ones(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript())
    item_id = _imported_item(conn, tmp_path)
    with (
        patch.object(builtin_stage_hooks, "BUILTIN", stage_hooks.PipelineHooks(name="b")),
        use_extensions([]),
    ):
        full = item_docs_from_rows(conn, item_id, target_tokens=_TARGET, overlap_tokens=_OVERLAP)
        own = episode_docs_from_rows(conn, item_id, target_tokens=_TARGET, overlap_tokens=_OVERLAP)
    assert full == own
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


def test_a_kg_row_is_its_canonicals_and_two_members_of_one_group_are_one_row(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Plan row 22, M1: the index names an entity by its canonical, as every reader does; the
    row's text is the item's own node's, and the first member in node order wins."""
    from sqlalchemy import text

    kg = _kg(
        "ep-1",
        [
            {"id": "topic:open-source-ai", "type": "Topic", "properties": {"label": "OSS AI"}},
            {"id": "topic:trails", "type": "Topic", "properties": {"label": "Trails"}},
            {"id": "topic:open-models", "type": "Topic", "properties": {"label": "Open models"}},
        ],
    )
    _write(tmp_path, "0001 - One", _full_doc(), body=_transcript(), kg=kg)
    item_id = _imported_item(conn, tmp_path)
    conn.execute(
        text(
            "UPDATE corpus.entities SET canonical_id = (SELECT entity_id FROM corpus.entities "
            "WHERE natural_id = 'topic:open-models') "
            "WHERE natural_id IN ('topic:open-source-ai', 'topic:open-models')"
        )
    )
    rows = episode_docs_from_rows(conn, item_id, target_tokens=_TARGET, overlap_tokens=_OVERLAP)
    topics = [(m["source_id"], t) for _, t, m in rows if m["doc_type"] == "kg_topic"]
    assert [s for s, _ in topics] == ["topic:open-models", "topic:trails"]
    assert "OSS AI" in topics[0][1]
    conn.rollback()
