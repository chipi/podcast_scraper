"""0081: a bridge identity whose id names no row takes the alias that is its row, on rows."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest
from sqlalchemy import create_engine, func, select, update
from sqlalchemy.engine import Engine

from podcast_scraper.db.corpus_checks import run_check, select_checks
from podcast_scraper.db.corpus_rows import item_row
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_migrations,
    corpus_revision,
    entities,
    item_sidecars,
    migration_receipts,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0081_bridge_ids_on_their_rows as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
    UndoRefused,
    VerifyFailed,
)
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_corpus_rows import _news
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

SOURCE = "source:blog0000000000000000"


@pytest.fixture
def engine(url: str) -> Iterator[Engine]:  # noqa: F811
    eng = create_engine(normalize_url(url))
    yield eng
    with eng.begin() as c:
        for table in reversed(corpus_metadata.sorted_tables):
            if table is corpus_revision:
                c.execute(corpus_revision.update().values(revision=0))
            else:
                c.execute(table.delete())
    eng.dispose()


@pytest.fixture
def migrator(engine: Engine) -> Iterator[Engine]:
    made = migrator_engine(worker_database_url())
    yield made
    made.dispose()


def _ident(iid: str, label: str, aliases: List[str]) -> Dict[str, Any]:
    return {
        "id": iid,
        "type": iid.split(":", 1)[0],
        "aliases": list(aliases),
        "sources": {"gi": True, "kg": True},
        "display_name": label,
    }


def _merge(gi: str, kg: str, label: str) -> Dict[str, Any]:
    return {"gi_id": gi, "kg_id": kg, "gi_name": label, "kg_name": label, "similarity": 1.0}


def _bridge(n: int, idents: List[Dict[str, Any]], merges: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A bridge body as the builder writes it: identities sorted by id."""
    return {
        "schema_version": "1.0",
        "episode_id": f"ep{n}",
        "emitted_at": "2026-11-01T00:00:00Z",
        "identities": sorted(idents, key=lambda r: str(r["id"])),
        "fuzzy_merges": merges,
    }


#: The two prod entries (record §2), each with neighbours that keep its position.
KURT = _bridge(
    1,
    [
        _ident("topic:ideology-propaganda-state", "ideology", []),
        _ident("topic:k-rt-sorunu", "kürt sorunu", ["topic:kurt-sorunu"]),
        _ident("topic:methodology-prosopographic", "methodology", []),
    ],
    [_merge("topic:k-rt-sorunu", "topic:kurt-sorunu", "kürt sorunu")],
)
TESRIFAT = _bridge(
    2,
    [
        _ident("topic:history-national-post", "history", []),
        _ident("topic:merasimi-rifat-te", "teşrifat merasimi", ["topic:merasimi-tesrifat"]),
        _ident("topic:methodology-research", "methodology", []),
    ],
    [_merge("topic:merasimi-rifat-te", "topic:merasimi-tesrifat", "teşrifat merasimi")],
)
#: A bridge every entry of which names a row: never written.
CLEAN = _bridge(3, [_ident("topic:ideology-propaganda-state", "ideology", [])], [])

ROWS: List[Tuple[str, str]] = [
    ("topic:kurt-sorunu", "kürt sorunu"),
    ("topic:merasimi-tesrifat", "teşrifat merasimi"),
    ("topic:ideology-propaganda-state", "ideology"),
    ("topic:methodology-prosopographic", "methodology"),
    ("topic:history-national-post", "history"),
    ("topic:methodology-research", "methodology"),
]


def _seed(
    engine: Engine,
    bodies: Dict[int, Dict[str, Any]],
    rows: List[Tuple[str, str]] = ROWS,
    canonical: Optional[Dict[str, str]] = None,
) -> Dict[int, str]:
    """One source, an item per body (not served, as prod's two), each with that bridge and a
    ``turns`` sidecar, and an entity row per ``rows``; ``canonical`` points a row at another.
    ``{number: item natural id}``."""
    ids: Dict[int, str] = {}
    with engine.begin() as c:
        source_id = c.execute(
            sources.insert()
            .values(natural_id=SOURCE, content_type="news_article", title="Blog")
            .returning(sources.c.source_id)
        ).scalar_one()
        made: Dict[str, int] = {}
        for nid, label in rows:
            eid = c.execute(
                entities.insert()
                .values(
                    natural_id=nid,
                    type=nid.split(":", 1)[0],
                    label=label,
                    normalized_label=" ".join(label.lower().split()),
                    canonical_id=0,
                )
                .returning(entities.c.entity_id)
            ).scalar_one()
            c.execute(update(entities).where(entities.c.entity_id == eid).values(canonical_id=eid))
            made[nid] = eid
        for nid, target in (canonical or {}).items():
            c.execute(
                update(entities)
                .where(entities.c.entity_id == made[nid])
                .values(canonical_id=made[target])
            )
        for n, body in bodies.items():
            row = item_row(
                _news(
                    item_id=f"item:news_article:{n:04d}",
                    source_id=SOURCE,
                    url=f"https://blog.example/{n}",
                    serveable="none",
                )
            )
            item_id = c.execute(
                content_items.insert()
                .values(**row, source_id=source_id, source_attrs={})
                .returning(content_items.c.item_id)
            ).scalar_one()
            c.execute(item_sidecars.insert().values(item_id=item_id, kind="bridge", body=body))
            c.execute(
                item_sidecars.insert().values(item_id=item_id, kind="turns", body={"turns": [n]})
            )
            ids[n] = row["natural_id"]
    return ids


def _list(tmp_path: Path, entries: List[Tuple[str, str, str]]) -> Path:
    path = tmp_path / "0081.json"
    doc = {
        "migration": m.MIGRATION_ID,
        "entries": [{"item": i, "old": o, "new": n} for i, o, n in entries],
    }
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _prod_list(tmp_path: Path, ids: Dict[int, str]) -> Path:
    return _list(
        tmp_path,
        [
            (ids[1], "topic:k-rt-sorunu", "topic:kurt-sorunu"),
            (ids[2], "topic:merasimi-rifat-te", "topic:merasimi-tesrifat"),
        ],
    )


def _run(migrator: Engine, list_file: Path, expected: Optional[m.Listed] = None, **kw: Any) -> Any:
    """Run 0081 with ``list_file`` as apply's list; verify's constants are the list's pairs
    unless ``expected`` is given (the shipped constants name prod's items, not these)."""
    migration = m.BridgeIdsOnTheirRowsMigration()
    migration.list_file = list_file
    migration.expected = expected if expected is not None else m.parse_list(list_file.read_bytes())
    return run_migration(migrator, migration, options={}, **kw)


def _sidecars(engine: Engine) -> Dict[Tuple[str, str], Any]:
    with engine.connect() as c:
        rows = c.execute(
            select(content_items.c.natural_id, item_sidecars.c.kind, item_sidecars.c.body).join(
                content_items, content_items.c.item_id == item_sidecars.c.item_id
            )
        ).all()
    return {(r[0], r[1]): r[2] for r in rows}


def _stamps(engine: Engine) -> Dict[str, Any]:
    with engine.connect() as c:
        rows = c.execute(select(content_items.c.natural_id, content_items.c.updated_at)).all()
    return dict((r[0], r[1]) for r in rows)


def _receipts_by_table(engine: Engine) -> Dict[str, int]:
    with engine.connect() as c:
        rows = c.execute(
            select(migration_receipts.c.target_table, func.count())
            .select_from(
                migration_receipts.join(
                    corpus_migrations,
                    corpus_migrations.c.migration_id == migration_receipts.c.migration_id,
                )
            )
            .where(corpus_migrations.c.natural_id == m.MIGRATION_ID)
            .group_by(migration_receipts.c.target_table)
        ).all()
    return dict((r[0], int(r[1])) for r in rows)


def _json_entity_ids(engine: Engine) -> List[str]:
    with engine.connect() as c:
        return list(run_check(c, select_checks(["json_entity_ids"])[0]).examples)


def test_each_listed_entry_takes_its_row_and_nothing_else_moves(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine, {1: KURT, 2: TESRIFAT, 3: CLEAN})
    before, stamps = _sidecars(engine), _stamps(engine)
    assert len(_json_entity_ids(engine)) == 2
    outcome = _run(migrator, _prod_list(tmp_path, ids))
    after = _sidecars(engine)
    kurt = after[(ids[1], "bridge")]
    assert kurt["identities"] == [
        KURT["identities"][0],
        _ident("topic:kurt-sorunu", "kürt sorunu", ["topic:k-rt-sorunu"]),
        KURT["identities"][2],
    ]
    assert kurt["fuzzy_merges"] == KURT["fuzzy_merges"]
    assert {k: v for k, v in kurt.items() if k != "identities"} == {
        k: v for k, v in KURT.items() if k != "identities"
    }
    tes = after[(ids[2], "bridge")]
    assert tes["identities"][1] == _ident(
        "topic:merasimi-tesrifat", "teşrifat merasimi", ["topic:merasimi-rifat-te"]
    )
    assert tes["fuzzy_merges"] == TESRIFAT["fuzzy_merges"]
    for key, body in before.items():
        if key not in {(ids[1], "bridge"), (ids[2], "bridge")}:
            assert after[key] == body
    now = _stamps(engine)
    assert {k for k in now if now[k] != stamps[k]} == {ids[1], ids[2]}
    assert _receipts_by_table(engine) == {"item_sidecars": 2, "content_items": 2}
    counts = outcome.result["counts"]
    assert (counts["bridges"], counts["entries"], counts["refused"]) == (2, 2, 0)
    assert outcome.result["verify"]["ok"] is True
    assert _json_entity_ids(engine) == []


def test_an_entry_whose_new_id_sorts_elsewhere_moves_to_its_place_in_id_order(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    body = _bridge(
        1,
        [
            _ident("topic:bbb", "bbb", []),
            _ident("topic:zz-old", "aaa", ["topic:aaa"]),
        ],
        [_merge("topic:zz-old", "topic:aaa", "aaa")],
    )
    ids = _seed(engine, {1: body}, rows=[("topic:aaa", "aaa"), ("topic:bbb", "bbb")])
    _run(migrator, _list(tmp_path, [(ids[1], "topic:zz-old", "topic:aaa")]))
    after = _sidecars(engine)[(ids[1], "bridge")]
    assert [r["id"] for r in after["identities"]] == ["topic:aaa", "topic:bbb"]
    assert after["identities"][0]["aliases"] == ["topic:zz-old"]


def test_other_aliases_keep_their_order_and_the_old_id_comes_last(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    body = _bridge(
        1,
        [
            _ident(
                "topic:k-rt-sorunu", "kürt sorunu", ["kurdish question", "topic:kurt-sorunu", "x"]
            )
        ],
        [],
    )
    ids = _seed(engine, {1: body})
    _run(migrator, _list(tmp_path, [(ids[1], "topic:k-rt-sorunu", "topic:kurt-sorunu")]))
    after = _sidecars(engine)[(ids[1], "bridge")]
    assert after["identities"][0]["aliases"] == ["kurdish question", "x", "topic:k-rt-sorunu"]


def _refusal_case(case: str) -> Tuple[Dict[str, Any], List[Tuple[str, str]], Dict[str, str], str]:
    """(body, entity rows, canonical pointers, the reason the refusal names)."""
    rows = list(ROWS)
    canonical: Dict[str, str] = {}
    idents = [_ident("topic:k-rt-sorunu", "kürt sorunu", ["topic:kurt-sorunu"])]
    reason = ""
    if case == "label":
        rows = [("topic:kurt-sorunu", "kurdish question"), *ROWS[1:]]
        reason = "label"
    elif case == "not_canonical":
        canonical = {"topic:kurt-sorunu": "topic:ideology-propaganda-state"}
        reason = "canonical"
    elif case == "no_alias_row":
        idents = [_ident("topic:k-rt-sorunu", "kürt sorunu", ["topic:nowhere"])]
        reason = "alias"
    elif case == "two_alias_rows":
        idents = [
            _ident(
                "topic:k-rt-sorunu",
                "kürt sorunu",
                ["topic:kurt-sorunu", "topic:history-national-post"],
            )
        ]
        reason = "alias"
    elif case == "person":
        idents = [_ident("person:k-rt", "kürt sorunu", ["topic:kurt-sorunu"])]
        reason = "topic"
    elif case == "new_is_another_id":
        idents.append(_ident("topic:kurt-sorunu", "kürt sorunu", []))
        reason = "collision"
    elif case == "new_in_another_alias":
        idents.append(_ident("topic:ideology-propaganda-state", "ideology", ["topic:kurt-sorunu"]))
        reason = "collision"
    elif case == "two_onto_one":
        idents.append(_ident("topic:kurt-old", "kürt sorunu", ["topic:kurt-sorunu"]))
        reason = "collision"
    return _bridge(1, idents, []), rows, canonical, reason


@pytest.mark.parametrize(
    "case",
    [
        "label",
        "not_canonical",
        "no_alias_row",
        "two_alias_rows",
        "person",
        "new_is_another_id",
        "new_in_another_alias",
        "two_onto_one",
    ],
)
def test_an_entry_with_no_row_the_rule_does_not_take_refuses_the_run_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str
) -> None:
    body, rows, canonical, reason = _refusal_case(case)
    ids = _seed(engine, {1: body}, rows=rows, canonical=canonical)
    before, stamps = _sidecars(engine), _stamps(engine)
    path = _list(tmp_path, [(ids[1], "topic:k-rt-sorunu", "topic:kurt-sorunu")])
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, path)
    message = str(refused.value)
    assert ids[1] in message and reason in message
    assert _sidecars(engine) == before and _stamps(engine) == stamps
    assert _receipts_by_table(engine) == {}


@pytest.mark.parametrize("change", ["missing", "extra", "other_id"])
def test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, change: str
) -> None:
    ids = _seed(engine, {1: KURT, 2: TESRIFAT})
    entries = [
        (ids[1], "topic:k-rt-sorunu", "topic:kurt-sorunu"),
        (ids[2], "topic:merasimi-rifat-te", "topic:merasimi-tesrifat"),
    ]
    if change == "missing":
        entries = entries[:1]
    elif change == "extra":
        entries.append(("tag:elsewhere", "topic:k-rt-s", "topic:kurt-sorunu"))
    else:
        entries[0] = (ids[1], "topic:k-rt-s", "topic:kurt-sorunu")
    before = _sidecars(engine)
    with pytest.raises(RowsRefused, match="list"):
        _run(migrator, _list(tmp_path, entries))
    assert _sidecars(engine) == before and _receipts_by_table(engine) == {}


def test_the_dry_run_writes_nothing_and_counts_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine, {1: KURT, 2: TESRIFAT})
    before, stamps = _sidecars(engine), _stamps(engine)
    outcome = _run(migrator, _prod_list(tmp_path, ids), dry_run=True)
    assert outcome.result["counts"]["entries"] == 2
    assert outcome.result["verify"]["ok"] is True
    assert _sidecars(engine) == before and _stamps(engine) == stamps


def test_a_second_apply_is_refused_and_undo_then_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine, {1: KURT, 2: TESRIFAT, 3: CLEAN})
    path = _prod_list(tmp_path, ids)
    before, stamps = _sidecars(engine), _stamps(engine)
    _run(migrator, path)
    applied = _sidecars(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, path)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == 4
    assert _sidecars(engine) == before and _stamps(engine) == stamps
    _run(migrator, path)
    assert _sidecars(engine) == applied


def test_undo_refuses_when_a_rewritten_body_changed_after_the_apply(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine, {1: KURT, 2: TESRIFAT})
    _run(migrator, _prod_list(tmp_path, ids))
    changed = copy.deepcopy(_sidecars(engine)[(ids[1], "bridge")])
    changed["emitted_at"] = "2026-12-20T00:00:00Z"
    with engine.begin() as c:
        item = c.execute(
            select(content_items.c.item_id).where(content_items.c.natural_id == ids[1])
        ).scalar_one()
        c.execute(
            update(item_sidecars)
            .where(item_sidecars.c.item_id == item, item_sidecars.c.kind == "bridge")
            .values(body=changed)
        )
    held = _sidecars(engine)
    with pytest.raises(UndoRefused):
        undo_migration(migrator, m.MIGRATION_ID)
    assert _sidecars(engine) == held


def test_verify_fails_and_nothing_lands_when_the_rewrite_is_not_the_rule(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify recomputes the expected body from the receipts and the list, not from the apply's
    rewrite, so a wrong rewrite (here: the old id dropped instead of kept as an alias) fails it."""
    ids = _seed(engine, {1: KURT, 2: TESRIFAT})
    real = m.rewritten

    def dropped(body: Dict[str, Any], old: str, new: str) -> Dict[str, Any]:
        out = real(body, old, new)
        for ident in out["identities"]:
            if ident["id"] == new:
                ident["aliases"] = [a for a in ident["aliases"] if a != old]
        return out

    monkeypatch.setattr(m, "rewritten", dropped)
    before = _sidecars(engine)
    with pytest.raises(VerifyFailed):
        _run(migrator, _prod_list(tmp_path, ids))
    assert _sidecars(engine) == before and _receipts_by_table(engine) == {}


def test_verify_checks_its_own_constants_not_the_list_apply_read(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """The list file and verify's constants are two things: a list that names an entry the
    constants do not (here one item more) passes apply's selection check and fails verify, and
    nothing lands. Step 8's condition 1 (database, 2026-12-16)."""
    ids = _seed(engine, {1: KURT, 2: TESRIFAT})
    path = _prod_list(tmp_path, ids)
    only_one = {ids[1]: ("topic:k-rt-sorunu", "topic:kurt-sorunu")}
    before = _sidecars(engine)
    with pytest.raises(VerifyFailed, match="constants"):
        _run(migrator, path, expected=only_one)
    assert _sidecars(engine) == before and _receipts_by_table(engine) == {}


def test_a_rewritten_fuzzy_merge_gi_id_fails_verify_and_nothing_lands(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The merge record keeps the GI id the build merged (database's ruling): an apply that also
    rewrote ``fuzzy_merges[*].gi_id`` to the new id fails verify. Step 8's condition 2."""
    ids = _seed(engine, {1: KURT, 2: TESRIFAT})
    real = m.rewritten

    def gi_id_too(body: Dict[str, Any], old: str, new: str) -> Dict[str, Any]:
        out = real(body, old, new)
        for merge in out.get("fuzzy_merges") or []:
            if merge.get("gi_id") == old:
                merge["gi_id"] = new
        return out

    monkeypatch.setattr(m, "rewritten", gi_id_too)
    before = _sidecars(engine)
    with pytest.raises(VerifyFailed):
        _run(migrator, _prod_list(tmp_path, ids))
    assert _sidecars(engine) == before and _receipts_by_table(engine) == {}


def test_the_shipped_constants_are_the_shipped_list() -> None:
    assert m.EXPECTED == m.load_list()


def test_the_shipped_list_is_the_records_two_entries() -> None:
    assert m.load_list() == {
        "tag:blogger.com,1999:blog-1793063735579568706.post-7556576044575364143": (
            "topic:k-rt-sorunu",
            "topic:kurt-sorunu",
        ),
        "tag:blogger.com,1999:blog-1793063735579568706.post-1515154927178009499": (
            "topic:merasimi-rifat-te",
            "topic:merasimi-tesrifat",
        ),
    }
