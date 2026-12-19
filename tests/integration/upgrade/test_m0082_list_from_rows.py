"""0082's list builder (``scripts/measure/m0082/list_from_rows.py``) against a small rows corpus.

The plumbing runs on a stand-in cut. The cut itself runs only when a checkout carrying the ad rule
is named in ``M0082_COMMON`` (the run that measures the list names it); there the list's dropped seqs
are compared with what the stage hook answers in memory on the same rows.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import pytest
from sqlalchemy import create_engine, insert, text
from sqlalchemy.engine import Engine

from podcast_scraper import extensions, stage_hooks
from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import documents, item_nodes, segments
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.stage_hooks import PipelineHooks
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests.integration.upgrade.test_m0082_adfree_cut_on_rows import (  # noqa: F401
    _entity,
    _item,
    engine,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration]

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "measure" / "m0082" / "list_from_rows.py"

LINE = "We went to the lab and looked at how the eye sees colour in the dark. "
OPENER = "This episode is sponsored by IG. "
BODY = "IG brings your entire portfolio together in one place. "
ADDRESS = "Go to ig.com slash show.\n"
PITCH = "With IG you can trade shares, options and more.\n"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("list_from_rows_m0082", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _talk(label: str, first: bool, n: int) -> List[str]:
    """``n`` sentences of host talk as screenplay segments: the first opens the turn."""
    head = f"{label}: " if first else f"\n{label}: "
    return [head + LINE.strip() + " "] + [LINE] * (n - 1)


def _screenplay(read: Sequence[str]) -> List[str]:
    """Host talk, a sponsor turn made of ``read``, then host talk again."""
    return (
        _talk("Host", True, 80) + ["\nSponsor: " + read[0], *read[1:]] + _talk("Host", False, 80)
        if read
        else _talk("Host", True, 160)
    )


READS: Dict[str, List[str]] = {
    "with-address": [OPENER, BODY, ADDRESS],
    "no-address": [OPENER, BODY, PITCH],
    "no-ad": [],
}


def _document(c: Any, item: int, variant: str, texts: Sequence[str]) -> None:
    doc = c.execute(
        insert(documents)
        .values(
            item_id=item,
            kind="transcript",
            variant=variant,
            version=1,
            change_kind="created",
            body_sha256=hashlib.sha256("".join(texts).encode("utf-8")).hexdigest(),
        )
        .returning(documents.c.document_id)
    ).scalar_one()
    c.execute(
        insert(segments),
        [
            {
                "item_id": item,
                "document_id": doc,
                "seq": seq,
                "start_ms": seq * 1000,
                "end_ms": seq * 1000 + 900,
                "text": t,
                "speaker_label": "Sponsor" if t.lstrip("\n").startswith("Sponsor") else "Host",
                "speaker_role": None,
                "voice_type": None,
                "voice_id": "SPEAKER_01" if "Sponsor" in t else "SPEAKER_00",
                "speaker_id": None,
                "source_segment_id": f"s{seq}",
            }
            for seq, t in enumerate(texts)
        ],
    )


@pytest.fixture
def world(engine: Engine) -> Dict[str, int]:  # noqa: F811
    """Three served episodes whose raw and ad-free documents hold the same segments (an ad-free
    document the cut has not touched yet), and the KG of the first."""
    items: Dict[str, int] = {}
    with engine.begin() as c:
        source = ensure_source(
            c, {"feed": {"feed_id": generate_feed_id("https://l.example/feed.xml"), "title": "S"}}
        )
        for name, read in READS.items():
            item = _item(c, source, f"list-{name}")
            items[name] = item
            texts = _screenplay(read)
            _document(c, item, "raw", texts)
            _document(c, item, "adfree", texts)
        ig = _entity(c, "org:ig", "org", "IG")
        host = _entity(c, "person:host", "person", "Host Person")
        topic = _entity(c, "topic:colour", "topic", "colour")
        for pos, (ent, props) in enumerate(
            [(ig, {}), (host, {"name": "Host Person", "role": "host"}), (topic, {})]
        ):
            c.execute(
                insert(item_nodes).values(
                    item_id=items["with-address"], entity_id=ent, position=pos, props=props
                )
            )
    return items


def _built(database_url: str, tmp_path: Path) -> Tuple[Dict[str, Any], Dict[str, int]]:
    mod = _load()
    conn = mod.read_only_connection(database_url)
    try:
        doc, counts = mod.build_list(conn, "test")
        mod.write_list(doc, tmp_path / "list.json")
        return doc, counts
    finally:
        conn.rollback()
        conn.close()


def _hook(drop_seqs: Sequence[int]) -> Any:
    def hook(rows: Sequence[Any]) -> Any:
        return [r.seq for r in rows if r.seq not in set(drop_seqs)], {"regions": []}

    return hook


def test_the_plumbing_lists_only_the_items_the_cut_changes(
    world: Dict[str, int], url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    hooks = PipelineHooks(name="t", adfree_cut_from_rows=_hook([80, 81, 82]))
    monkeypatch.setattr(stage_hooks, "_all", lambda: iter([hooks]))
    doc, counts = _built(url, tmp_path)
    assert doc["migration"] == "0082_adfree_cut_on_rows" and doc["measured_on"] == "test"
    assert [i["item"] for i in doc["items"]] == [
        "list-no-ad",
        "list-no-address",
        "list-with-address",
    ]
    assert all(i["dropped_seqs"] == [80, 81, 82] for i in doc["items"])
    assert all(len(i["adfree_sha256"]) == 64 for i in doc["items"])
    # The IG pair: named in the cut segments (80 to 82 are the sponsor read only on the two with
    # one; on the no-ad item they are talk, which names no one). Host and topic nodes are not pairs.
    assert doc["kg_removed"] == [{"item": "list-with-address", "entity": "org:ig"}]
    assert counts["served"] == 3 and counts["listed"] == 3 and counts["sha_not_segments"] == 0
    assert json.loads((tmp_path / "list.json").read_text(encoding="utf-8")) == doc
    assert (tmp_path / "list.json").read_text(encoding="utf-8").endswith("}\n")


def test_the_command_line_writes_the_list_and_never_prints_the_url(
    world: Dict[str, int],
    url: str,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    hooks = PipelineHooks(name="t", adfree_cut_from_rows=_hook([80, 81, 82]))
    monkeypatch.setattr(stage_hooks, "_all", lambda: iter([hooks]))
    out = tmp_path / "cli.json"
    args = ["--database-url", url, "--measured-on", "rhx", "--out", str(out)]
    assert _load().main(args) == 0
    shown = capsys.readouterr()
    assert url not in shown.out + shown.err and "podcast:podcast" not in shown.out + shown.err
    assert json.loads(out.read_text(encoding="utf-8"))["measured_on"] == "rhx"


def test_an_item_the_cut_leaves_alone_is_not_listed(
    world: Dict[str, int], url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    hooks = PipelineHooks(name="t", adfree_cut_from_rows=_hook([]))
    monkeypatch.setattr(stage_hooks, "_all", lambda: iter([hooks]))
    doc, counts = _built(url, tmp_path)
    assert doc["items"] == [] and doc["kg_removed"] == [] and counts["unchanged"] == 3


def test_the_session_cannot_write(world: Dict[str, int], url: str) -> None:  # noqa: F811
    conn = _load().read_only_connection(url)
    try:
        with pytest.raises(Exception, match="read-only"):
            conn.execute(text("UPDATE corpus.content_items SET title = 'x'"))
    finally:
        conn.rollback()
        conn.close()
    with create_engine(normalize_url(url)).connect() as other:
        assert (
            other.execute(
                text("SELECT count(*) FROM corpus.content_items WHERE title = 'x'")
            ).scalar_one()
            == 0
        )


@pytest.fixture
def common() -> Iterator[str]:
    path = os.environ.get("M0082_COMMON")
    if not path:
        pytest.skip("M0082_COMMON names no checkout carrying the ad rule")
    yield path


def test_the_listed_seqs_are_what_the_cut_gives_in_memory(
    world: Dict[str, int],
    url: str,  # noqa: F811
    tmp_path: Path,
    common: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load()
    # Discovery is once per process and the session found no extension; this run's own is the
    # checkout's, found on a path the test puts back.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(extensions, "_discovered", None)
    assert mod.load_common(common) and stage_hooks.provides_adfree_cut_from_rows()
    doc, _ = _built(url, tmp_path)
    expected: Dict[str, List[int]] = {}
    with create_engine(normalize_url(url)).connect() as c:
        for name, item in world.items():
            rows = c.execute(
                text(
                    "SELECT s.seq, s.text, s.start_ms, s.end_ms, s.voice_id, s.speaker_label"
                    " FROM corpus.segments s JOIN corpus.documents d USING (document_id)"
                    " WHERE s.item_id = :i AND d.variant = 'raw' ORDER BY s.seq"
                ),
                {"i": item},
            ).all()
            answer = stage_hooks.adfree_cut_from_rows(rows)
            assert answer is not None
            kept = set(answer[0])
            dropped = [r.seq for r in rows if r.seq not in kept]
            if dropped:
                expected[f"list-{name}"] = dropped
    assert {i["item"]: i["dropped_seqs"] for i in doc["items"]} == expected
    # The read with an address is cut (the opener's segment at least); the item with no ad is not.
    assert "list-with-address" in expected and "list-no-ad" not in expected


def test_a_continuation_with_its_own_label_inline_is_not_listed_as_dropped() -> None:
    from tests.integration.upgrade import test_m0082_adfree_cut_on_rows as apply_tests

    builder = _load()
    raw = apply_tests._RAW
    own = [SimpleNamespace(**r) for r in apply_tests._adfree_after_the_ad("SPEAKER_00")]
    other = [SimpleNamespace(**r) for r in apply_tests._adfree_after_the_ad("SPEAKER_04")]
    assert builder.dropped_seqs(raw, [0, 2, 3], own) == []
    assert builder.dropped_seqs(raw, [0, 2, 3], other) == [1]
    for rows in (own, other):
        segs = [dict(vars(r)) for r in rows]
        ns: Any = SimpleNamespace(raw_rows=raw, segs=segs)
        assert builder.dropped_seqs(raw, [0, 2, 3], rows) == apply_tests.m._ItemCut._dropped(
            ns, [0, 2, 3]
        )
