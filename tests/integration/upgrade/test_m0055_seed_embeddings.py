"""0055: corpus.embeddings seeded from the vectors a LanceDB index already holds."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import pytest
from sqlalchemy import delete, select, update
from sqlalchemy.engine import Engine

# critical_path: the fast PR suite runs it, so the migration it covers counts toward patch coverage
# (codecov/patch on #2685: 41% without it, 98% with it).
pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

pytest.importorskip("lancedb")

from podcast_scraper.db.importers.corpus_items import import_corpus  # noqa: E402
from podcast_scraper.db.schema import (  # noqa: E402
    content_items,
    embeddings,
    index_fingerprints,
    migration_runs,
)
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402
from podcast_scraper.upgrade.migrations.m0055_seed_embeddings_from_lance import (  # noqa: E402
    SeedEmbeddingsFromLanceMigration,
)
from podcast_scraper.upgrade.outcome_hook import plan_key  # noqa: E402
from podcast_scraper.upgrade.rows import (  # noqa: E402
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
    VerifyFailed,
)
from tests._database import worker_database_url  # noqa: E402
from tests.integration.search.test_two_tier_rows import (  # noqa: E402,F401
    _build,
    _corpus,
    _DIM,
    _Embed,
    engine,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401
from tests.unit.podcast_scraper.search.test_rows_source import (  # noqa: E402
    _full_doc,
    _REGISTRY,
    _SPANISH,
    _write,
)

Vectors = Dict[Tuple[str, str], Tuple[str, list]]


@pytest.fixture
def migrator(engine: Engine) -> Iterator[Engine]:  # noqa: F811
    made = migrator_engine(worker_database_url())
    yield made
    made.dispose()


def _vectors(engine: Engine) -> Vectors:  # noqa: F811
    with engine.connect() as c:
        rows = c.execute(
            select(
                embeddings.c.kind,
                embeddings.c.object_id,
                embeddings.c.text_hash,
                embeddings.c.vector,
            )
        ).all()
    return {(r[0], r[1]): (r[2], [round(float(x), 6) for x in r[3]]) for r in rows}


def _as_the_file_build_left_it(engine: Engine, root: Path, lance: Path) -> Vectors:  # noqa: F811
    """An index built, then the vectors and fingerprints the rows build stored taken away: what
    prod has before the seed (an index the file build made, and an empty embeddings table)."""
    embed = _Embed()
    _build(engine, root, lance, embed)
    built = _vectors(engine)
    with engine.begin() as c:
        c.execute(delete(embeddings))
        c.execute(delete(index_fingerprints))
    return built


def _seed(migrator: Engine, lance: Path) -> Dict[str, Any]:
    outcome = run_migration(
        migrator, SeedEmbeddingsFromLanceMigration(), options={"search_index": str(lance)}
    )
    return dict(outcome.result["counts"])


def test_a_seed_stores_every_vector_the_index_holds_and_the_next_build_embeds_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    built = _as_the_file_build_left_it(engine, root, lance)
    assert built and _vectors(engine) == {}
    counts = _seed(migrator, lance)
    assert counts["seeded"] == len(built)
    assert counts["text_differs"] == counts["not_in_index"] == counts["stored_already"] == 0
    assert _vectors(engine) == built
    embed = _Embed()
    _build(engine, root, lance, embed)
    assert embed.texts == []


def test_the_plan_has_one_entry_per_served_item_not_one_per_row(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    """On prod's copy the per-row plan was 725,210 entries (125 MB), too big for git."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    built = _as_the_file_build_left_it(engine, root, lance)
    outcome = run_migration(
        migrator,
        SeedEmbeddingsFromLanceMigration(),
        dry_run=True,
        options={"search_index": str(lance)},
    )
    with engine.connect() as c:
        plan = c.execute(
            select(migration_runs.c.plan).where(migration_runs.c.run_id == outcome.run_id)
        ).scalar_one()
        served = sorted(
            c.execute(
                select(content_items.c.natural_id).where(content_items.c.served > 0)
            ).scalars()
        )
    assert [p["meta"] for p in plan] == sorted(plan_key(s) for s in served)
    assert sum(p["counts"]["embeddings"] for p in plan) == len(built)


def test_a_document_whose_text_changed_since_the_index_is_left_for_the_build(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    built = _as_the_file_build_left_it(engine, root, lance)
    with engine.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.natural_id == "ep-2")
            .values(title="Episode 2, retitled")
        )
    counts = _seed(migrator, lance)
    assert counts["text_differs"] == 1
    seeded = _vectors(engine)
    assert ("episode_title", "ep-2") not in seeded
    assert set(seeded) == set(built) - {("episode_title", "ep-2")}
    embed = _Embed()
    _build(engine, root, lance, embed)
    assert embed.texts == ["Episode 2, retitled"]


def test_a_stored_key_is_never_written_over_and_a_missing_row_is_counted(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    built = _as_the_file_build_left_it(engine, root, lance)
    kept = ("episode_title", "ep-1")
    with engine.begin() as c:
        c.execute(
            embeddings.insert().values(
                kind=kept[0],
                object_id=kept[1],
                model="sentence-transformers/all-MiniLM-L6-v2",
                text_hash="written-by-get-or-embed",
                dims=_DIM,
                vector=[0.5] * _DIM,
            )
        )
    gone = LanceDBBackend(str(lance), embed_dim=_DIM).prune_episode_rows("segment", "ep-2", set())
    assert gone
    meta = LanceDBBackend(str(lance)).read_index_meta()
    assert meta is not None
    model = meta["embedding_model"]
    with engine.begin() as c:
        c.execute(update(embeddings).values(model=model))
    counts = _seed(migrator, lance)
    assert counts["stored_already"] == 1
    assert counts["not_in_index"] == gone
    assert _vectors(engine)[kept][0] == "written-by-get-or-embed"
    assert len(_vectors(engine)) == len(built) - gone


def test_a_chunk_in_another_language_has_no_vector_to_seed(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _write(
        root,
        "0001 - Episode 1",
        _full_doc(episode_id="ep-1", guid="guid-1", title="Episodio 1", language="es"),
        body=_SPANISH,
    )
    with engine.begin() as c:
        import_corpus(c, root, registry=_REGISTRY, unlisted="review")
    built = _as_the_file_build_left_it(engine, root, lance)
    counts = _seed(migrator, lance)
    assert counts["no_vector_kind"] > 0
    assert counts["seeded"] == len(built)


def test_an_item_no_longer_served_is_not_seeded_though_the_index_still_holds_it(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    built = _as_the_file_build_left_it(engine, root, lance)
    with engine.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.natural_id == "ep-2")
            .values(served=0, unusable=True)
        )
    _seed(migrator, lance)
    seeded = _vectors(engine)
    assert seeded and set(seeded) < set(built)
    assert ("episode_title", "ep-1") in seeded
    assert ("episode_title", "ep-2") not in seeded


def test_a_run_without_the_index_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    with pytest.raises(RowsRefused, match="--search-index"):
        run_migration(migrator, SeedEmbeddingsFromLanceMigration())
    with pytest.raises(RowsRefused, match="embedding_model"):
        run_migration(
            migrator,
            SeedEmbeddingsFromLanceMigration(),
            options={"search_index": str(tmp_path / "nothing")},
        )


def test_the_undo_deletes_what_the_seed_wrote(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    _as_the_file_build_left_it(engine, root, lance)
    _seed(migrator, lance)
    assert _vectors(engine)
    undo_migration(migrator, SeedEmbeddingsFromLanceMigration().id)
    assert _vectors(engine) == {}


def test_a_corpus_with_gi_rows_and_no_hook_for_them_is_refused_and_nothing_seeded(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    from tests.integration.search.test_two_tier_rows import _one_insight, _with_hooks

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    _as_the_file_build_left_it(engine, root, lance)
    _one_insight(engine)
    with _with_hooks(), pytest.raises(RowsRefused, match="index_rows_from_rows"):
        _seed(migrator, lance)
    assert _vectors(engine) == {}


def test_each_kind_is_counted_and_a_vector_of_other_dims_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    built = _as_the_file_build_left_it(engine, root, lance)
    backend = LanceDBBackend(str(lance))
    meta = backend.read_index_meta() or {}
    by_kind: Dict[str, int] = {}
    for kind, _object_id in built:
        by_kind[kind] = by_kind.get(kind, 0) + 1
    meta_path = lance / "index_meta.json"
    import json

    meta_path.write_text(json.dumps({**meta, "embed_dim": _DIM + 1}), encoding="utf-8")
    with pytest.raises(RowsRefused, match="dims"):
        _seed(migrator, lance)
    assert _vectors(engine) == {}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    counts = _seed(migrator, lance)
    assert {k[len("seeded: ") :]: v for k, v in counts.items() if k.startswith("seeded: ")} == (
        by_kind
    )
    assert counts["duplicate_key"] == 0


def test_the_verify_holds_a_seed_whose_rows_are_its_documents(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    built = _as_the_file_build_left_it(engine, root, lance)
    outcome = run_migration(
        migrator, SeedEmbeddingsFromLanceMigration(), options={"search_index": str(lance)}
    )
    verify = outcome.result["verify"]
    assert verify["ok"] and f"{len(built)} seeded rows present" in verify["message"]


class _Corrupted(SeedEmbeddingsFromLanceMigration):
    """The seed, then one fault the verify must find: ``extra`` row, ``text`` hash, ``dims``."""

    def __init__(self, fault: str) -> None:
        super().__init__()
        self.fault = fault

    def apply_rows(self, ctx: Any) -> Any:
        result = super().apply_rows(ctx)
        key = sorted(self._seeded)[0]
        if self.fault == "extra":
            ctx.rows.insert(
                "embeddings",
                {
                    "kind": "episode_title",
                    "object_id": "not-an-item",
                    "model": self._model,
                    "text_hash": "0" * 64,
                    "dims": _DIM,
                    "vector": [0.0] * _DIM,
                },
            )
        elif self.fault == "text":
            self._seeded[key] = "f" * 64
            ctx.conn.execute(
                update(embeddings)
                .where(embeddings.c.kind == key[0], embeddings.c.object_id == key[1])
                .values(text_hash="f" * 64)
            )
        else:
            self._dims = _DIM + 1
        return result


@pytest.mark.parametrize(
    ("fault", "named"),
    [("extra", "expected"), ("text", "another text"), ("dims", "other dims")],
)
def test_the_verify_refuses_a_seed_that_is_not_its_documents(
    engine: Engine, migrator: Engine, tmp_path: Path, fault: str, named: str  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    _as_the_file_build_left_it(engine, root, lance)
    with pytest.raises(VerifyFailed, match=named):
        run_migration(migrator, _Corrupted(fault), options={"search_index": str(lance)})
    assert _vectors(engine) == {}


def test_an_index_without_embed_dim_is_refused_and_nothing_seeded(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    """Without ``embed_dim`` no vector's length could be checked (fable review, 2026-11-30)."""
    import json

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    _as_the_file_build_left_it(engine, root, lance)
    meta = LanceDBBackend(str(lance)).read_index_meta() or {}
    meta.pop("embed_dim", None)
    (lance / "index_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RowsRefused, match="embed_dim"):
        _seed(migrator, lance)
    assert _vectors(engine) == {}


def test_an_index_that_holds_none_of_the_served_vectors_is_refused_not_applied(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    """A valid index of another corpus seeds nothing; applied, it would block the real run as
    "applied already" (fable review, 2026-11-30). Refused, nothing is recorded and the real index
    seeds afterwards."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    built = _as_the_file_build_left_it(engine, root, lance)
    with engine.begin() as c:
        names = dict(c.execute(select(content_items.c.item_id, content_items.c.natural_id)).all())
        c.execute(update(content_items).values(natural_id=content_items.c.natural_id + "-other"))
    with pytest.raises(RowsRefused, match="matched none"):
        _seed(migrator, lance)
    assert _vectors(engine) == {}
    with engine.begin() as c:
        for item_id, natural_id in names.items():
            c.execute(
                update(content_items)
                .where(content_items.c.item_id == item_id)
                .values(natural_id=natural_id)
            )
    assert _seed(migrator, lance)["seeded"] == len(built)


def test_a_seed_on_a_table_already_holding_every_vector_is_not_refused(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    """Nothing to seed because the rows build stored every vector first is not a wrong index."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    built = _vectors(engine)
    counts = _seed(migrator, lance)
    assert counts["seeded"] == 0
    assert counts["stored_already"] == len(built)


def test_a_full_table_with_an_item_the_index_lacks_is_not_refused(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    """Every match stored already and an episode added after the index was built: nothing
    matched to seed, but the index is this corpus's (database, 2026-11-30)."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    added = {k for k in _vectors(engine) if k[0] == "transcript" and "ep-2" in k[1]}
    assert added
    gone = LanceDBBackend(str(lance), embed_dim=_DIM).prune_episode_rows("segment", "ep-2", set())
    assert gone == len(added)
    with engine.begin() as c:
        for kind, object_id in added:
            c.execute(
                delete(embeddings).where(
                    (embeddings.c.kind == kind) & (embeddings.c.object_id == object_id)
                )
            )
    counts = _seed(migrator, lance)
    assert counts["seeded"] == 0
    assert counts["not_in_index"] == len(added)
    assert counts["stored_already"] > 0


def test_the_undo_leaves_a_row_that_was_there_before_the_seed(
    engine: Engine, migrator: Engine, tmp_path: Path  # noqa: F811
) -> None:
    """A key stored before the seed gets no receipt, so the undo cannot delete it (fable review,
    2026-11-30)."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    built = _vectors(engine)
    kept = ("episode_title", "ep-1")
    with engine.begin() as c:
        c.execute(
            delete(embeddings).where(
                ~((embeddings.c.kind == kept[0]) & (embeddings.c.object_id == kept[1]))
            )
        )
        c.execute(delete(index_fingerprints))
    counts = _seed(migrator, lance)
    assert counts["stored_already"] == 1
    assert _vectors(engine) == built
    undo_migration(migrator, SeedEmbeddingsFromLanceMigration().id)
    assert _vectors(engine) == {kept: built[kept]}
