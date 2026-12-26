"""An item's KG artifact rebuilt from rows, against its file, over the whole app-validation corpus,
and the corpus graph built from it.

Not rebuilt, as nothing served reads them (database, 2026-11-30): the ``extraction`` block and the
edges' order. The fixture's KG files predate the writer's shape (``kg/v3.py``): they hold no
Source node, no HAS_ITEM edge and no edge ``properties``, and ``published_at`` with no offset
(stored as UTC). Those are taken off the rebuild before comparing; nothing else may differ.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

#: corpus_0027's trim of ``item_nodes.props`` as database decided it (2026-11-30, option A): the
#: keys ``artifacts_from_rows.kg_node_properties`` rebuilds go, the item's own spelling stays.
TRIM_0027 = (
    "UPDATE {table} SET props = props - 'role' - 'slug' - "
    "(CASE WHEN props->>'name' = props->>'label' THEN 'name' ELSE '' END)"
)


#: Why corpus_0027's cases run on legacy topics (database, 2026-12-01): 0027 runs at schema head on
#: empty corpus tables, before any import (the cut-over's ``db upgrade``, then ``import-corpus``), so
#: it never meets a CADR-003 id. Its trim drops every ``slug``; the importer's ``stored_node_props``
#: keeps one that differs from the id's tail, and the rebuild cases below test that kept slug.


def _legacy_topic_ids(kg: Dict[str, Any]) -> Dict[str, Any]:
    """``kg`` with each Topic's id its plain slug (``topic:`` + ``slug``), as before CADR-003."""
    legacy = {
        n["id"]: f"topic:{n['properties']['slug']}"
        for n in kg["nodes"]
        if n["type"] == "Topic" and (n.get("properties") or {}).get("slug")
    }
    text = json.dumps(kg)
    for new, old in legacy.items():
        text = text.replace(json.dumps(new), json.dumps(old))
    out: Dict[str, Any] = json.loads(text)
    return out


def _legacy_topic_slugs(corpus: Path, into: Path) -> Path:
    """A copy of ``corpus`` whose Topic nodes hold their id's tail as ``slug``: the rows 0027 meets.
    A merged id has no one legacy id across items, so the slug follows the id, not the reverse."""
    shutil.copytree(corpus, into)
    for path in sorted(into.rglob("*.kg.json")):
        kg = json.loads(path.read_text(encoding="utf-8"))
        for node in kg["nodes"]:
            if node.get("type") == "Topic" and "slug" in (node.get("properties") or {}):
                node["properties"]["slug"] = node["id"].partition(":")[2]
        path.write_text(json.dumps(kg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return into


def _untrimmed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Import props as rows written before corpus_0027 hold them: the importer trims at insert, so
    without this there is nothing left for the migration's trim to do."""
    from podcast_scraper.db.importers import corpus_kg

    monkeypatch.setattr(
        corpus_kg,
        "stored_node_props",
        lambda props, written_id="": dict(props) if isinstance(props, dict) else {},
    )


def _trim_0027(conn: Any) -> int:
    """Trim every node's props as corpus_0027 will, in ``conn``'s transaction; the rows changed."""
    from sqlalchemy import text

    from podcast_scraper.db.schema import item_nodes

    changed = conn.execute(
        text(TRIM_0027.format(table=item_nodes.fullname) + " WHERE props ?| array['role','slug']")
    ).rowcount
    left = conn.execute(
        text(
            f"SELECT count(*) FROM {item_nodes.fullname}"  # nosec B608
            " WHERE props ?| array['role','slug']"
        )
    ).scalar_one()
    assert left == 0
    return int(changed)


def _differences(path: str, a: Any, b: Any, out: List[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            where = f"{path}.{k}" if path else k
            if k not in b:
                out.append(f"missing {where}")
            elif k not in a:
                out.append(f"extra {where}")
            else:
                _differences(where, a[k], b[k], out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _differences(f"{path}[{i}]", x, y, out)
    elif a != b:
        out.append(f"differs {path}")


def _as_fixture_shape(rows_kg: Dict[str, Any]) -> Dict[str, Any]:
    """The rebuild with what the fixture's older shape lacks taken off (see the module doc)."""
    out: Dict[str, Any] = json.loads(json.dumps(rows_kg))
    out["nodes"] = [n for n in out["nodes"] if n["type"] != "Source"]
    out["edges"] = [e for e in out["edges"] if e["type"] != "HAS_ITEM"]
    for e in out["edges"]:
        if not e.get("properties"):
            e.pop("properties", None)
    for n in out["nodes"]:
        props = n["properties"]
        if n["type"] == "ContentItem" and props.get("published_at", "").endswith("+00:00"):
            props["published_at"] = props["published_at"][: -len("+00:00")]
    return out


def test_every_items_kg_from_rows_is_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = [
            r
            for r in catalog_cache.cached_catalog(tmp_path / "none", viewer=Viewer.ADMIN)
            if r.kg_relative_path
        ]
    with read_connection(corpus_ro_engine()) as conn:
        built = kg_artifacts_from_rows(conn, [r.item_id for r in rows if r.item_id is not None])
    assert len(rows) == len(built) == 55
    differ = []
    for r in rows:
        file_kg = json.loads((APP_VALIDATION_CORPUS / r.kg_relative_path).read_text("utf-8"))
        file_kg.pop("extraction")
        assert r.item_id is not None
        rebuilt = _as_fixture_shape(built[r.item_id])
        key = lambda e: json.dumps(e, sort_keys=True)  # noqa: E731 - edge order is not kept
        file_kg["edges"] = sorted(file_kg["edges"], key=key)
        rebuilt["edges"] = sorted(rebuilt["edges"], key=key)
        if rebuilt != file_kg:
            differ.append(r.kg_relative_path)
    assert differ == []


@pytest.mark.parametrize("kinds", [("topic",), ("person", "org"), ("topic", "object")])
def test_an_items_kg_nodes_of_some_kinds_are_its_artifacts_nodes_of_those_kinds(
    tmp_path: Path, kinds: Tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """PX-1.1: ``kg_nodes_from_rows`` is the nodes of those kinds that ``kg_artifacts_from_rows``
    builds for each item, in its order, and leaves out an item with none; nothing for no kinds."""
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows, kg_nodes_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from tests._corpus_rows import corpus_rows_settled

    names = {"topic": "Topic", "person": "Person", "org": "Organization", "object": "Object"}
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        ids = [
            r.item_id
            for r in catalog_cache.cached_catalog(tmp_path / "none", viewer=Viewer.ADMIN)
            if r.kg_relative_path and r.item_id is not None
        ]
    with read_connection(corpus_ro_engine()) as conn:
        whole = kg_artifacts_from_rows(conn, ids)
        some = kg_nodes_from_rows(conn, ids, kinds)
        assert kg_nodes_from_rows(conn, ids, ()) == {}
    wanted = {names[k] for k in kinds}
    expected = {
        item_id: kept
        for item_id, kg in whole.items()
        if (kept := [n for n in kg["nodes"] if n["type"] in wanted])
    }
    assert some == expected
    assert sum(map(len, some.values())) > 0


def test_the_news_items_kg_nodes_are_read_in_fetches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The news items' nodes as one statement outlasted the 5 s statement_timeout in a starved
    cold start: A23's pairs on rhx_player_p46 cancelled it in both images (2026-12-26), skipping the
    news_nodes warm and failing /api/app/news with a 500. In FETCHes of a cursor
    (``engines.bulk_rows``) the timeout limits each FETCH; the nodes are the same."""
    from podcast_scraper.db import engines
    from podcast_scraper.db.artifacts_from_rows import kg_nodes_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        ids = [
            r.item_id
            for r in catalog_cache.cached_catalog(tmp_path / "none", viewer=Viewer.ADMIN)
            if r.kg_relative_path and r.item_id is not None
        ]
    with read_connection(corpus_ro_engine()) as conn:
        whole = kg_nodes_from_rows(conn, ids, ("topic", "person"))
        fetched: List[int] = []
        read = engines.bulk_rows

        def counted(conn: Any, statement: Any, **kw: Any) -> List[Tuple[Any, ...]]:
            rows = read(conn, statement, **kw)
            fetched.append(len(rows))
            return rows

        monkeypatch.setattr(engines, "bulk_rows", counted)
        assert kg_nodes_from_rows(conn, ids, ("topic", "person")) == whole
    assert fetched == [sum(map(len, whole.values()))] and fetched[0] > 0


def test_every_items_gi_from_rows_names_its_episode_and_show_as_its_file_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read as the 3.1 names (``gi_read_view``), the artifact's ``episode_id`` and each Insight's
    ``episode_id`` and ``show_id`` are the file's: the relational routes link an insight to its
    episode and show through them (rehearsal loop 2, 2026-12-03: empty over rows).

    The insight rows are Common's import (import-intelligence), which public's harness does not
    run: each file Insight is written here as a grounded row with one quote on the item's current
    document, read back in the same transaction and rolled back."""
    from sqlalchemy import create_engine, insert, select

    from podcast_scraper.db.artifacts_from_rows import gi_artifacts_from_rows
    from podcast_scraper.db.graph import not_superseded
    from podcast_scraper.db.schema import documents, evidence, insight_support, insights
    from podcast_scraper.db.settings import normalize_url
    from podcast_scraper.grounded_insights_view import gi_read_view
    from tests._corpus_rows import corpus_rows_settled
    from tests._database import worker_database_url

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = [
            r
            for r in catalog_cache.cached_catalog(tmp_path / "none", viewer=Viewer.ADMIN)
            if r.gi_relative_path
        ]
    files = {
        r.item_id: json.loads((APP_VALIDATION_CORPUS / r.gi_relative_path).read_text("utf-8"))
        for r in rows
    }
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as conn:
            tx = conn.begin()
            # Where Common is installed its import has written them already; only the rest.
            written = set(conn.execute(select(insights.c.natural_id)).scalars())
            for item_id, file_gi in files.items():
                doc = conn.execute(
                    select(documents.c.document_id)
                    .where(documents.c.item_id == item_id, not_superseded(documents))
                    .order_by(documents.c.document_id)
                    .limit(1)
                ).scalar_one()
                file_ids = [n["id"] for n in file_gi["nodes"] if n["type"] == "Insight"]
                for rank, natural_id in enumerate(file_ids):
                    if natural_id in written:
                        continue
                    insight_id = conn.execute(
                        insert(insights)
                        .values(
                            natural_id=natural_id,
                            item_id=item_id,
                            document_id=doc,
                            insight_type="claim",
                            rank=rank,
                            routing_tag="surface",
                            grounded=True,
                            text_origin="authored",
                            text=natural_id,
                        )
                        .returning(insights.c.insight_id)
                    ).scalar_one()
                    evidence_id = conn.execute(
                        insert(evidence)
                        .values(
                            natural_id=f"quote:{natural_id}",
                            item_id=item_id,
                            document_id=doc,
                            start_seq=0,
                            start_offset=0,
                            end_seq=0,
                            end_offset=5,
                            text=natural_id,
                        )
                        .returning(evidence.c.evidence_id)
                    ).scalar_one()
                    conn.execute(
                        insert(insight_support).values(
                            insight_id=insight_id, evidence_id=evidence_id, ord=0
                        )
                    )
            built = gi_artifacts_from_rows(
                conn, [i for i in files if i is not None], viewer=Viewer.ADMIN
            )
            tx.rollback()
    finally:
        engine.dispose()
    assert rows and len(built) == len(rows)

    def named(gi: Dict[str, Any]) -> Tuple[Any, Dict[str, Tuple[Any, Any]]]:
        insights = {
            n["id"]: (n["properties"].get("episode_id"), n["properties"].get("show_id"))
            for n in gi["nodes"]
            if n["type"] == "Insight"
        }
        return gi.get("episode_id"), insights

    differ = []
    compared = 0
    for r in rows:
        assert r.item_id is not None
        file_episode, file_insights = named(gi_read_view(files[r.item_id]))
        rows_episode, rows_insights = named(gi_read_view(built[r.item_id]))
        assert file_episode
        compared += len(rows_insights)
        if rows_episode != file_episode or any(
            file_insights.get(i) != v for i, v in rows_insights.items()
        ):
            differ.append(r.gi_relative_path)
    assert compared and differ == []


def test_every_props_reader_serves_the_same_after_corpus_0027_trims_the_props(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three readers of ``item_nodes.props`` (the KG artifact, the corpus KG index's rows, the
    search index's KG rows and so its embedded text) give the same on the fixture before and after
    corpus_0027's trim, in one rolled-back transaction: the search index does not drift at 0027
    (database, 2026-11-30)."""
    from sqlalchemy import create_engine

    from podcast_scraper.db import intents
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.settings import normalize_url
    from podcast_scraper.search.rows_source import episode_docs_from_rows
    from tests._corpus_rows import corpus_rows_settled
    from tests._database import worker_database_url

    _untrimmed(monkeypatch)
    corpus = _legacy_topic_slugs(APP_VALIDATION_CORPUS, tmp_path / "legacy-topics")
    catalog_cache.cached_catalog(corpus, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = [
            r
            for r in catalog_cache.cached_catalog(tmp_path / "none", viewer=Viewer.ADMIN)
            if r.kg_relative_path
        ]
    ids = [r.item_id for r in rows if r.item_id is not None]
    url = worker_database_url()
    assert url
    engine = create_engine(normalize_url(url))

    def served(conn: Any) -> Dict[str, Any]:
        return {
            "artifacts": kg_artifacts_from_rows(conn, ids),
            "kg_index": intents.kg_item_nodes(
                conn, ["podcast_episode", "news_article"], viewer=Viewer.ADMIN
            ),
            "search": {
                i: episode_docs_from_rows(conn, i, target_tokens=200, overlap_tokens=20)
                for i in ids
            },
        }

    try:
        with engine.connect() as conn:
            tx = conn.begin()
            before = served(conn)
            changed = _trim_0027(conn)
            after = served(conn)
            tx.rollback()
    finally:
        engine.dispose()
    # The fixture's KG nodes that hold a role or a slug (podcast_test, 2026-11-30).
    assert changed == 762
    assert len(before["artifacts"]) == len(before["search"]) == 55
    differ: List[str] = []
    _differences("", after, before, differ)
    assert differ == []


def _graph_state(graph: Any) -> Dict[str, Any]:
    return {
        "nodes": {nid: (n.type, n.payload, sorted(n.layers)) for nid, n in graph._nodes.items()},
        "typed": {nid: sorted(set(adj)) for nid, adj in graph._typed_adj.items()},
    }


def test_the_corpus_graph_from_rows_is_the_graph_from_the_files_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The KG layer, reconciled as the relational routes build it. The GI half is not compared:
    with an insight stage installed it still comes from the GI files through
    ``read_hooks.graph_artifacts``, which rows replace in row 13 (Common's GI from rows), so with
    the corpus dir absent it is empty. Both graphs are built without it, so this compares the same
    layer whether or not Common is installed.

    The fixture's KG files predate the writer's shape (kg/v3.py): they have no Source node, so the
    rows' graph has, beyond the files', each show's source node and its HAS_ITEM edges, and an
    episode's ``published_at`` carries its UTC offset. Those are taken off; nothing else of the KG
    layer may differ.

    A topic its items spell differently (one CADR-003 id from two labels) is shown by its entities
    row, which the files do not hold: the files' graph is given the same spellings."""
    from sqlalchemy import create_engine

    from podcast_scraper import read_hooks
    from podcast_scraper.db.artifacts_from_rows import topic_spellings_from_rows
    from podcast_scraper.db.settings import normalize_url
    from podcast_scraper.search.corpus_graph import CorpusGraph
    from tests._corpus_rows import corpus_rows_settled
    from tests._database import worker_database_url

    monkeypatch.setattr(read_hooks, "graph_artifacts", lambda *_a, **_k: ())
    missing = tmp_path / "no-corpus-here"
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    url = worker_database_url()
    assert url
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as conn:
            spellings = topic_spellings_from_rows(conn)
    finally:
        engine.dispose()
    assert spellings
    files = _graph_state(
        CorpusGraph.build(APP_VALIDATION_CORPUS, reconcile_hosts=True, topic_spellings=spellings)
    )
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _graph_state(CorpusGraph.build(missing, reconcile_hosts=True))
    assert not missing.exists()

    sources = {nid for nid, n in rows["nodes"].items() if n[0] == "podcast"}
    assert sources and not sources & set(files["nodes"])
    for nid in sources:
        rows["nodes"].pop(nid)
        rows["typed"].pop(nid, None)
    for nid, adj in rows["typed"].items():
        rows["typed"][nid] = [(n, t) for n, t in adj if not (t == "HAS_ITEM" and n in sources)]
    rows["typed"] = {k: v for k, v in rows["typed"].items() if v}
    for state in (files, rows):
        for nid, (ntype, payload, _layers) in state["nodes"].items():
            if ntype == "episode":
                payload.pop("published_at", None)
    differ = [
        (part, key, files[part].get(key), rows[part].get(key))
        for part in ("nodes", "typed")
        for key in sorted(set(files[part]) | set(rows[part]))
        if files[part].get(key) != rows[part].get(key)
    ]
    assert differ[:3] == [] and not differ


def test_a_merged_topic_in_the_corpus_graph_from_rows_is_its_entities_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CADR-003 mints one id from labels that differ ("tooling failure mode", "tooling failure
    modes"). The corpus graph shows the topic as every row-backed surface does, by its
    ``entities.label``, with the plain slug of a node carrying that label, not by whichever item
    was read last (database, 2026-12-01)."""
    from sqlalchemy import create_engine, text

    from podcast_scraper import read_hooks
    from podcast_scraper.db.settings import normalize_url
    from podcast_scraper.search.corpus_graph import CorpusGraph
    from tests._corpus_rows import corpus_rows_settled
    from tests._database import worker_database_url

    slugs: Dict[Tuple[str, str], set] = {}
    for path in sorted(APP_VALIDATION_CORPUS.rglob("*.kg.json")):
        for node in json.loads(path.read_text(encoding="utf-8"))["nodes"]:
            props = node.get("properties") or {}
            if node.get("type") == "Topic" and props.get("label"):
                slugs.setdefault((node["id"], props["label"]), set()).add(props.get("slug"))
    merged = {tid for tid, _ in slugs if sum(1 for t, _ in slugs if t == tid) > 1}
    assert merged, "the fixture holds no topic id minted from two labels"

    monkeypatch.setattr(read_hooks, "graph_artifacts", lambda *_a, **_k: ())
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        graph = CorpusGraph.build(tmp_path / "no-corpus-here", reconcile_hosts=True)
    url = worker_database_url()
    assert url
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as conn:
            labels: Dict[str, str] = dict(
                conn.execute(
                    text(
                        "SELECT natural_id, label FROM corpus.entities WHERE natural_id = ANY(:ids)"
                    ),
                    {"ids": sorted(merged)},
                ).all()
            )
    finally:
        engine.dispose()
    shown = {}
    for tid in sorted(merged):
        node = graph.get_node(tid)
        assert node is not None, tid
        shown[tid] = (node.payload.get("label"), node.payload.get("slug"))
    expected = {}
    for tid in sorted(merged):
        (slug,) = slugs[(tid, labels[tid])]
        expected[tid] = (labels[tid], slug)
    assert shown == expected


PROD_SHAPE = Path(__file__).resolve().parents[2] / "fixtures" / "kg-prod-shape"


def _imported_and_rebuilt(
    kg: Dict[str, Any], name: str, *, trimmed: bool
) -> Tuple[Any, Optional[Dict[str, Any]], datetime, Dict[str, bool]]:
    """``kg`` imported by ``import_kg`` under its own item and source, its props trimmed as
    corpus_0027 will when ``trimmed``, and rebuilt, in a rolled-back transaction."""
    from unittest import mock

    from sqlalchemy import create_engine, insert, select

    from podcast_scraper.db.artifacts_from_rows import kg_from_rows
    from podcast_scraper.db.corpus_entities import stored_node_props
    from podcast_scraper.db.importers.corpus_kg import import_kg
    from podcast_scraper.db.schema import content_items, entities, sources
    from podcast_scraper.db.settings import normalize_url
    from tests._database import worker_database_url

    item = next(n for n in kg["nodes"] if n["type"] == "ContentItem")
    source = next(n for n in kg["nodes"] if n["type"] == "Source")
    published = datetime.fromisoformat(item["properties"]["published_at"])
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as conn:
            tx = conn.begin()
            source_id = conn.execute(
                insert(sources)
                .values(
                    natural_id=source["id"],
                    raw_feed_id=item["properties"].get("feed_id"),
                    content_type=kg["content_type"],
                    title="The show's own title",
                )
                .returning(sources.c.source_id)
            ).scalar_one()
            item_id = conn.execute(
                insert(content_items)
                .values(
                    natural_id=kg["item_id"],
                    slug=f"prod-shape-{name}",
                    source_id=source_id,
                    external_item_id=kg["item_id"],
                    content_type=kg["content_type"],
                    title=item["properties"]["title"],
                    published_at=published,
                )
                .returning(content_items.c.item_id)
            ).scalar_one()
            # Rows as written before corpus_0027 (untrimmed) when ``trimmed``: the importer trims
            # at insert now, so the migration's trim has something to do.
            with mock.patch(
                "podcast_scraper.db.importers.corpus_kg.stored_node_props",
                (
                    (lambda props, written_id="": dict(props) if isinstance(props, dict) else {})
                    if trimmed
                    else stored_node_props
                ),
            ):
                written = import_kg(
                    conn, item_id, kg, published_at=published, content_type=kg["content_type"]
                )
            if trimmed:
                assert _trim_0027(conn) > 0
            rebuilt = kg_from_rows(conn, item_id)
            fillers: Dict[str, Any] = dict(
                conn.execute(
                    select(entities.c.natural_id, entities.c.filler).where(
                        entities.c.natural_id.in_([n["id"] for n in kg["nodes"]])
                    )
                ).all()
            )
            tx.rollback()
    finally:
        engine.dispose()
    return written, rebuilt, published, fillers


def _entity_nodes(kg: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [n for n in kg["nodes"] if n["type"] not in ("ContentItem", "Source")]


@pytest.mark.parametrize("trimmed", [False, True], ids=["props", "props-after-0027"])
def test_a_news_byline_and_publisher_rebuilt_from_rows_are_the_files(trimmed: bool) -> None:
    """A news article of prod's shape (``news_byline``): the byline Person and the publisher
    Organization hold a name and no label or role; the rebuild serves them so, with the byline's
    ``PARTICIPATES_IN`` edge. Compared by entity node: a news file's Source node is
    ``news/graph.py``'s, and its ``PUBLISHED_BY`` edge comes from the item's
    ``type_attrs.publisher_id``, which this import does not write."""
    kg = json.loads((PROD_SHAPE / "news_byline.kg.json").read_text(encoding="utf-8"))
    if trimmed:
        kg = _legacy_topic_ids(kg)
    written, rebuilt, _, _ = _imported_and_rebuilt(kg, f"news-{trimmed}", trimmed=trimmed)
    assert dict(written.unstored) == {"PUBLISHED_BY": 1}
    assert rebuilt is not None
    assert _entity_nodes(rebuilt) == _entity_nodes(kg)
    assert {
        "properties": {"name": "Wendy Nikel"},
        "id": "person:wendy-nikel",
        "type": "Person",
    } in (rebuilt["nodes"])
    byline = [e for e in kg["edges"] if e["type"] == "PARTICIPATES_IN"]
    assert byline and all(e in rebuilt["edges"] for e in byline)


@pytest.mark.parametrize("trimmed", [False, True], ids=["props", "props-after-0027"])
@pytest.mark.parametrize(
    "name", ["plain", "org_contributes", "host_and_guest", "role_differs", "name_differs"]
)
def test_a_prod_kg_imported_and_rebuilt_from_rows_is_its_file(name: str, trimmed: bool) -> None:
    """Prod's shape (tests/fixtures/kg-prod-shape, from snapshot-prod-20261129), imported by
    ``import_kg`` and rebuilt. Not kept, as nothing served reads them: the ``extraction`` block and
    the edges' order. Served differently on purpose: the Source title is the source row's, the
    show's own; prod's files hold the id title-cased (database, 2026-11-30). ``published_at`` is
    the UTC date too (``catalog_rows._publish_date``). With ``trimmed``, the props are as
    corpus_0027 leaves them and the rest is rebuilt (``kg_node_properties``)."""
    kg = json.loads((PROD_SHAPE / f"{name}.kg.json").read_text(encoding="utf-8"))
    if trimmed:
        kg = _legacy_topic_ids(kg)
    item, source = kg["nodes"][0], kg["nodes"][1]
    assert (item["type"], source["type"]) == ("ContentItem", "Source")
    written, rebuilt, published, _ = _imported_and_rebuilt(kg, name, trimmed=trimmed)
    assert dict(written.unstored) == {}
    assert rebuilt is not None
    assert rebuilt["nodes"][1]["properties"]["title"] == "The show's own title"
    expected = {k: v for k, v in kg.items() if k != "extraction"}
    expected["nodes"][1]["properties"]["title"] = "The show's own title"
    # A file's time with no offset is stored as UTC (name_differs holds one), not local time.
    utc = published.astimezone(timezone.utc) if published.tzinfo else published
    expected["nodes"][0]["properties"]["published_at"] = utc.replace(
        tzinfo=timezone.utc
    ).isoformat()
    order = lambda e: json.dumps(e, sort_keys=True)  # noqa: E731 - edge order is not kept
    expected["edges"] = sorted(expected["edges"], key=order)
    rebuilt["edges"] = sorted(rebuilt["edges"], key=order)
    differ: List[str] = []
    _differences("", rebuilt, expected, differ)
    assert differ == []


def test_a_cut_label_topic_is_imported_as_filler_by_its_plain_slug() -> None:
    """CADR-003: the id is word-sorted with stopwords dropped, so only the node's plain slug shows
    the label was cut. The import keeps that slug in the props and sets ``filler`` from it."""
    from podcast_scraper.graph_id_utils import slugify_label, topic_node_id

    whole, label = (
        "Trust in the age of AI and the role of the state in it",
        "Trust in the age of AI",
    )
    topic_id, slug = topic_node_id(whole), slugify_label(whole)
    kg = json.loads((PROD_SHAPE / "plain.kg.json").read_text(encoding="utf-8"))
    kg["nodes"].append(
        {"id": topic_id, "type": "Topic", "properties": {"label": label, "slug": slug}}
    )
    _written, rebuilt, _, fillers = _imported_and_rebuilt(kg, "cut-topic", trimmed=False)
    assert fillers[topic_id] is True
    assert rebuilt is not None
    (node,) = [n for n in rebuilt["nodes"] if n["id"] == topic_id]
    assert node["properties"]["slug"] == slug


def test_every_news_items_source_node_from_rows_is_its_file() -> None:
    """Plan row 24, item 11, the importer's path: a news item's Source node is ``news/graph.py``'s,
    and its title is the feed's own as the file writes it, which ``sources.title`` (the
    publisher's name, else the host) is not. Every news item of the fixture, its Source node and
    ContentItem node compared whole (the nightly path: ``test_corpus_writer``)."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from tests._news_kg import news_kg_files, news_nodes_differ

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    files = news_kg_files(APP_VALIDATION_CORPUS)
    assert len(files) == 7
    with read_connection(corpus_ro_engine()) as conn:
        assert news_nodes_differ(conn, files) == {}


def test_every_news_items_published_by_edge_from_rows_is_its_file() -> None:
    """A news item with a publisher has the file's ``PUBLISHED_BY`` edge from its Source to the
    publisher's org node, read from the item's ``type_attrs.publisher_id``; one without has none
    (rehearsal loop 3: the org node was served with no edge to it)."""
    from sqlalchemy import select

    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import content_items
    from tests._news_kg import news_kg_files

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    files = news_kg_files(APP_VALIDATION_CORPUS)
    published_by = lambda kg: [e for e in kg["edges"] if e["type"] == "PUBLISHED_BY"]  # noqa: E731
    want = {natural_id: published_by(kg) for natural_id, kg in files.items()}
    assert sum(1 for edges in want.values() if edges) == 4
    with read_connection(corpus_ro_engine()) as conn:
        ids = dict(
            conn.execute(
                select(content_items.c.natural_id, content_items.c.item_id).where(
                    content_items.c.natural_id.in_(sorted(files))
                )
            ).all()
        )
        built = kg_artifacts_from_rows(conn, list(ids.values()))
    assert {n: published_by(built[ids[n]]) for n in files} == want
