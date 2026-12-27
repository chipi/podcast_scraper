"""The news tables are built from float32 vectors embedded in batches (item 6, 2026-12-22).

On rhx, building the news table for 113,223 paragraph rows held a Python list of 384 floats per row
(about 12 KB, against 1.5 KB as float32): 2.5 GiB before the write and a 3.5 GiB peak, inside a
pipeline-llm container capped at 6 GiB. These tests pin the batch build to the per-row build's
table, row for row, and bound what the build allocates per row.
"""

from __future__ import annotations

import hashlib
import shutil
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import pytest

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")
np = pytest.importorskip("numpy")

from podcast_scraper.search import news_index, two_tier_indexer  # noqa: E402
from podcast_scraper.search.news_index import (  # noqa: E402
    AUX_TABLE,
    build_news_aux_table,
    build_news_table,
    news_rows,
    news_topic_rows,
    TABLE,
)
from tests.integration.conftest import requires  # noqa: E402

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus"
_DIM = 384


def _vector(text: str) -> Any:
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
    v = np.random.default_rng(seed).standard_normal(_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _embed_one(text: str, model_id: str, *, allow_download: bool) -> List[float]:
    return [float(x) for x in _vector(text)]


def _embed_many(texts: List[str], model_id: str, *, allow_download: bool, **_kw: Any) -> Any:
    return np.stack([_vector(t) for t in texts]).astype(np.float32)


def _per_row_build(lance: Path, rows: List[Dict[str, Any]], aux: List[Dict[str, Any]]) -> None:
    """The build as it was before item 6: one embed per row, Python float lists, create_table."""
    import lancedb

    from podcast_scraper.search.backends.lancedb_backend import _aux_schema

    db = lancedb.connect(str(lance))
    news = [dict(r, embedding=_embed_one(r["text"], "fake", allow_download=False)) for r in rows]
    db.create_table(TABLE, data=news, mode="overwrite")
    topics = [dict(r, embedding=_embed_one(r["text"], "fake", allow_download=False)) for r in aux]
    schema = _aux_schema(_DIM)
    ordered = [{name: row[name] for name in schema.names} for row in topics]
    db.create_table(AUX_TABLE, data=ordered, schema=schema, mode="overwrite")


def _table(lance: Path, name: str):
    import lancedb

    return lancedb.connect(str(lance)).open_table(name).to_arrow()


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    shutil.copytree(_FIXTURE / "v3", root, ignore=shutil.ignore_patterns("lance_index"))
    return root


def test_the_batch_build_writes_the_per_row_build_s_tables(
    corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(two_tier_indexer, "_embed_many", _embed_many)
    monkeypatch.setattr(news_index, "EMBED_BATCH", 3)  # several batches and a short last one
    rows, aux = news_rows(corpus), news_topic_rows(corpus)
    assert len(rows) > 3 and aux

    before, after = tmp_path / "before", tmp_path / "after"
    _per_row_build(before, rows, aux)
    assert build_news_table(after, rows, "fake", allow_download=False) == len(rows)
    assert build_news_aux_table(after, aux, "fake", allow_download=False) == len(aux)

    for name in (TABLE, AUX_TABLE):
        old, new = _table(before, name), _table(after, name)
        assert new.schema == old.schema, name
        for column in old.column_names:
            if column != "embedding":
                assert new.column(column).to_pylist() == old.column(column).to_pylist(), column
        assert np.array_equal(
            np.stack(new.column("embedding").to_numpy(zero_copy_only=False)),
            np.stack(old.column("embedding").to_numpy(zero_copy_only=False)),
        ), name
    assert "embedding" not in rows[0], "the build must not add vectors to the caller's rows"


@requires("sentence_transformers")
def test_a_batch_encode_gives_each_text_s_single_encode_within_float32_rounding(
    corpus: Path,
) -> None:
    texts = [r["text"] for r in news_rows(corpus)]
    model = "sentence-transformers/all-MiniLM-L6-v2"
    batch = two_tier_indexer._embed_many(texts, model, allow_download=False)
    single = np.array(
        [two_tier_indexer._embed(t, model, allow_download=False) for t in texts], dtype=np.float32
    )
    assert batch.dtype == np.float32 and batch.shape == single.shape
    assert float(np.max(np.abs(batch - single))) < 1e-5


def test_the_build_allocates_float32_vectors_not_a_float_list_per_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """20,000 rows of 384 dimensions: per-row Python float lists cost about 12 KB a row (240 MB);
    float32 vectors cost 1.5 KB (30 MB). Arrow and Lance allocate outside tracemalloc."""
    n = 20_000

    def zeros(texts: List[str], model_id: str, *, allow_download: bool, **_kw: Any) -> Any:
        return np.zeros((len(texts), _DIM), dtype=np.float32)

    def zero(text: str, model_id: str, *, allow_download: bool) -> List[float]:
        # as two_tier_indexer._embed returns: a new Python float per dimension
        return [float(x) for x in np.full(_DIM, 0.5, dtype=np.float32)]

    monkeypatch.setattr(two_tier_indexer, "_embed_many", zeros, raising=False)
    monkeypatch.setattr(two_tier_indexer, "_embed", zero)
    rows = [
        {
            "id": f"item-{i}#p0",
            "item_id": f"item-{i}",
            "text": f"paragraph {i}",
            "language": "en",
            "published_at": "2026-12-22",
            "metadata_relative_path": "",
        }
        for i in range(n)
    ]
    tracemalloc.start()
    try:
        assert build_news_table(tmp_path / "lance", rows, "fake", allow_download=False) == n
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(f"tracemalloc peak {peak / 2**20:.1f} MiB for {n} rows")
    assert peak < n * 2_500, f"peak {peak / 2**20:.1f} MiB for {n} rows"


def test_the_tables_are_written_from_batches_of_write_batch_rows_with_the_same_content(
    corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Handed one whole Arrow table, LanceDB's create_table raised the process's high-water RSS by
    400 MiB for the news table's 113,223 rows; handed a reader of 1,024-row batches, by 156 MiB
    (synthetic rows of rhx's shape, lancedb 0.41.0, batch 5, 2026-12-27). Lance allocates outside
    tracemalloc, so this pins the hand-over: one create_table call a table, so a failed write
    still keeps the old table, fed batches of at most WRITE_BATCH rows."""
    import lancedb
    import pyarrow as pa

    monkeypatch.setattr(two_tier_indexer, "_embed_many", _embed_many)
    monkeypatch.setattr(news_index, "WRITE_BATCH", 2, raising=False)
    rows, aux = news_rows(corpus), news_topic_rows(corpus)
    assert len(rows) > 2 and len(aux) > 2

    seen: Dict[str, List[Any]] = {}
    create_table = lancedb.db.LanceDBConnection.create_table

    def spy(self: Any, name: str, data: Any = None, *args: Any, **kwargs: Any) -> Any:
        seen.setdefault(name, []).append(type(data).__name__)
        if isinstance(data, pa.RecordBatchReader):
            batches = list(data)
            seen[name].append([b.num_rows for b in batches])
            data = pa.RecordBatchReader.from_batches(data.schema, batches)
        return create_table(self, name, data, *args, **kwargs)

    monkeypatch.setattr(lancedb.db.LanceDBConnection, "create_table", spy)
    before, after = tmp_path / "before", tmp_path / "after"
    _per_row_build(before, rows, aux)
    seen.clear()
    assert build_news_table(after, rows, "fake", allow_download=False) == len(rows)
    assert build_news_aux_table(after, aux, "fake", allow_download=False) == len(aux)

    for name, n in ((TABLE, len(rows)), (AUX_TABLE, len(aux))):
        kinds = seen.get(name)
        assert kinds and kinds[0] == "RecordBatchReader", (name, kinds)
        assert len(kinds) == 2, f"{name}: one create_table call, got {kinds}"
        sizes = kinds[1]
        assert sum(sizes) == n and max(sizes) <= 2, (name, sizes)
        old, new = _table(before, name), _table(after, name)
        assert new.schema == old.schema, name
        for column in old.column_names:
            if column != "embedding":
                assert new.column(column).to_pylist() == old.column(column).to_pylist(), column
        assert np.array_equal(
            np.stack(new.column("embedding").to_numpy(zero_copy_only=False)),
            np.stack(old.column("embedding").to_numpy(zero_copy_only=False)),
        ), name


def test_a_batch_that_fails_inside_the_write_keeps_the_old_tables(
    corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batches are built while Lance writes, so a batch that fails fails inside create_table: the
    overwrite is not committed and the previous tables keep serving, as an embedding failure
    before the write always did."""
    monkeypatch.setattr(two_tier_indexer, "_embed_many", _embed_many)
    rows, aux = news_rows(corpus), news_topic_rows(corpus)
    lance = tmp_path / "lance"
    assert build_news_table(lance, rows, "fake", allow_download=False) == len(rows)
    assert build_news_aux_table(lance, aux, "fake", allow_download=False) == len(aux)
    before = {name: _table(lance, name).to_pylist() for name in (TABLE, AUX_TABLE)}

    monkeypatch.setattr(news_index, "WRITE_BATCH", 2, raising=False)
    calls = {"n": 0}
    vector_column = news_index._vector_column

    def fails_second(vectors: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("batch failed")
        return vector_column(vectors)

    monkeypatch.setattr(news_index, "_vector_column", fails_second)
    changed = [dict(r, text=r["text"] + " changed") for r in rows]
    with pytest.raises(RuntimeError):
        build_news_table(lance, changed, "fake", allow_download=False)
    calls["n"] = 0
    with pytest.raises(RuntimeError):
        build_news_aux_table(
            lance, [dict(r, text=r["text"] + " x") for r in aux], "fake", allow_download=False
        )
    for name in (TABLE, AUX_TABLE):
        assert _table(lance, name).to_pylist() == before[name], name
