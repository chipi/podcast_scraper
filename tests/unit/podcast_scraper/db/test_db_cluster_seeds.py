"""The storyline registry's history seeds as rows (plan row 24, item 10a; corpus_0031)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Connection

from podcast_scraper.db import cluster_seeds
from podcast_scraper.db.importers.corpus_groupings import (
    Groupings,
    import_groupings,
    publish_groupings,
    STORYLINES,
)
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

pytestmark = pytest.mark.usefixtures("conn")

_SEED = "enrichments/storyline_registry.seed.json"


def _rows(conn: Connection) -> list[tuple[Any, ...]]:  # noqa: F811
    return [
        tuple(r)
        for r in conn.execute(
            text(
                "SELECT seed_id, registry, taken_build_id IS NOT NULL, taken_at IS NOT NULL,"
                " withdrawn_at IS NOT NULL FROM corpus.cluster_registry_seeds ORDER BY seed_id"
            )
        ).all()
    ]


def _storylines(seeded_from: Any = None) -> dict[str, Any]:
    registry: dict[str, Any] = {"next_id": 2, "storylines": {}}
    if seeded_from is not None:
        registry["seeded_from"] = seeded_from
    return {"clusters": [], "registry": registry}


def _build(conn: Connection, seeded_from: Any = None) -> int:  # noqa: F811
    written = publish_groupings(conn, Groupings(payloads={STORYLINES: _storylines(seeded_from)}))
    assert written.build_id is not None
    return written.build_id


def test_a_seed_is_written_pending_taken_once_oldest_first_and_withdrawn_only_while_pending(
    conn: Connection,  # noqa: F811
) -> None:
    assert cluster_seeds.write_seed(conn, "s-1", {"next_id": 1})
    assert not cluster_seeds.write_seed(conn, "s-1", {"next_id": 9})
    assert cluster_seeds.write_seed(conn, "s-2", {"next_id": 2})
    conn.execute(
        text(
            "UPDATE corpus.cluster_registry_seeds SET written_at = written_at - interval '1 hour'"
            " WHERE seed_id = 's-1'"
        )
    )
    assert _rows(conn) == [
        ("s-1", {"next_id": 1}, False, False, False),
        ("s-2", {"next_id": 2}, False, False, False),
    ]
    build = _build(conn)
    assert cluster_seeds.take_pending_seed(conn, build) == {
        "seed_id": "s-1",
        "registry": {"next_id": 1},
    }
    assert not cluster_seeds.withdraw_seed(conn, "s-1")
    assert cluster_seeds.withdraw_seed(conn, "s-2")
    assert not cluster_seeds.withdraw_seed(conn, "s-2")
    assert not cluster_seeds.withdraw_seed(conn, "s-unknown")
    assert cluster_seeds.take_pending_seed(conn, build) is None
    assert _rows(conn) == [
        ("s-1", {"next_id": 1}, True, True, False),
        ("s-2", {"next_id": 2}, False, False, True),
    ]


def test_a_taken_seed_stays_taken_after_its_build_is_pruned(conn: Connection) -> None:  # noqa: F811
    cluster_seeds.write_seed(conn, "s-1", {"next_id": 1})
    build = _build(conn)
    assert cluster_seeds.take_pending_seed(conn, build) is not None
    _build(conn)
    _build(conn)
    assert (
        conn.execute(
            text("SELECT count(*) FROM corpus.cluster_builds WHERE build_id = :b"), {"b": build}
        ).scalar_one()
        == 0
    )
    assert _rows(conn) == [("s-1", {"next_id": 1}, False, True, False)]
    assert cluster_seeds.take_pending_seed(conn, None) is None


def _corpus(root: Path, seeded_from: Any, seed: Any) -> None:
    path = root / STORYLINES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_storylines(seeded_from)), encoding="utf-8")
    if seed is not None:
        (root / _SEED).write_text(json.dumps(seed), encoding="utf-8")


_FILE = {"id": "s-1", "created_at": 1.0, "registry": {"next_id": 7}, "report": {"r": 1}}


@pytest.mark.parametrize(
    "seeded_from, seed, want",
    [
        pytest.param(None, _FILE, [("s-1", {"next_id": 7}, False, False, False)], id="pending"),
        pytest.param("s-0", _FILE, [("s-1", {"next_id": 7}, False, False, False)], id="newer"),
        pytest.param("s-1", _FILE, [], id="taken"),
        pytest.param(None, None, [], id="none"),
        pytest.param(None, {"id": "s-1"}, [], id="no_registry"),
    ],
)
def test_import_corpus_imports_a_pending_seed_file_once(
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    seeded_from: Any,
    seed: Any,
    want: list[tuple[Any, ...]],
) -> None:
    """Common's ``seed_status``: a seed file is pending while its id is not the published
    registry's ``seeded_from``; a taken one is in the build already."""
    _corpus(tmp_path, seeded_from, seed)
    written = import_groupings(conn, tmp_path)
    assert written.seeds == len(want)
    assert _rows(conn) == want
    assert import_groupings(conn, tmp_path).seeds == 0
    assert _rows(conn) == want
