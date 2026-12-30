"""``podcast_scraper db import-corpus``: a file corpus into the corpus schema, one transaction."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from sqlalchemy import create_engine, func, select, text

from podcast_scraper.db.cli_handlers import parse_db_argv, run_db_cli
from podcast_scraper.db.schema import content_items, search_chunks
from podcast_scraper.extensions import use_extensions
from tests._corpus_rows import _empty_corpus_tables
from tests._database import captured_statements, worker_database_url

LOG = logging.getLogger(__name__)


@pytest.fixture(autouse=True)
def _database_url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    url = worker_database_url()
    if url is None:
        pytest.fail("set PODCAST_TEST_DATABASE_URL (make test-db-up)")
    monkeypatch.setenv("PODCAST_DATABASE_URL", url)
    # Plan row 22 H4: the import and the projections build connect as pipeline_rw; the test
    # database's owner stands in for it.
    monkeypatch.setenv("PODCAST_DATABASE_PIPELINE_RW_URL", url)
    yield url
    # The command commits; the worker's database is shared with every later test.
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            _empty_corpus_tables(conn)
    finally:
        engine.dispose()


def _corpus(root: Path) -> Path:
    meta = root / "metadata"
    meta.mkdir(parents=True)
    for stem, title in (("a", "First"), ("b", None)):
        feed = {"feed_id": "show", "title": "A show"} if title else {"feed_id": "show"}
        doc = {
            "feed": feed,
            "episode": {"episode_id": stem, "title": title or "Second"},
        }
        (meta / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    (meta / "c.metadata.json").write_text(
        json.dumps({"feed": {"feed_id": "untitled"}, "episode": {"episode_id": "c", "title": "C"}}),
        encoding="utf-8",
    )
    return root


def _items(url: str) -> int:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return int(conn.execute(select(func.count()).select_from(content_items)).scalar_one())
    finally:
        engine.dispose()


def test_it_writes_the_corpus_and_prints_what_it_refused(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _items(_database_url)
    code = run_db_cli(
        parse_db_argv(["import-corpus", "--root", str(_corpus(tmp_path)), "--unlisted", "review"]),
        LOG,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "wrote sources 1, items 2," in out
    assert "refused: 1" in out and "REFUSED metadata/c.metadata.json" in out
    assert _items(_database_url) == before + 2


def test_it_prints_each_skipped_sidecar_on_its_own_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _corpus(tmp_path)
    (root / "metadata" / "a.context.json").write_text("[not json", encoding="utf-8")
    assert (
        run_db_cli(
            parse_db_argv(["import-corpus", "--root", str(root), "--unlisted", "review"]), LOG
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "skipped: 1" in out and "SKIPPED metadata/a.metadata.json: context sidecar" in out
    assert "skipped [(" not in out


def test_a_dry_run_writes_nothing(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _items(_database_url)
    args = parse_db_argv(
        ["import-corpus", "--root", str(_corpus(tmp_path)), "--dry-run", "--unlisted", "review"]
    )
    assert run_db_cli(args, LOG) == 0
    assert "would write sources 1, items 2," in capsys.readouterr().out
    assert _items(_database_url) == before


def _hooked(monkeypatch: pytest.MonkeyPatch, hook: Callable[[Any, Path], None]) -> None:
    from podcast_scraper import stage_hooks

    hooks = stage_hooks.PipelineHooks(name="test-gi", corpus_rows_imported=(hook,))
    real = stage_hooks._all
    monkeypatch.setattr(stage_hooks, "_all", lambda: iter([*real(), hooks]))


def test_the_corpus_rows_hooks_write_in_the_import_after_its_items_and_only_with_derived(
    tmp_path: Path, _database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Common's identity and GI rows (``corpus_rows_imported``) name the items, and the groupings
    name them: they are written between the two, in the import's transaction. ``--no-derived``
    (the cut-over) runs Common's imports itself, so the hooks do not run there."""
    seen: list[tuple[int, Path, bool]] = []

    def _hook(conn: Any, root: Path) -> None:
        items = conn.execute(select(func.count()).select_from(content_items)).scalar_one()
        seen.append((int(items), root, conn.in_transaction()))

    _hooked(monkeypatch, _hook)
    root = _corpus(tmp_path)
    assert (
        run_db_cli(
            parse_db_argv(
                ["import-corpus", "--root", str(root), "--no-derived", "--unlisted", "review"]
            ),
            LOG,
        )
        == 0
    )
    assert seen == []
    engine = create_engine(_database_url)
    try:
        with engine.begin() as conn:
            _empty_corpus_tables(conn)
    finally:
        engine.dispose()
    assert (
        run_db_cli(
            parse_db_argv(["import-corpus", "--root", str(root), "--unlisted", "review"]), LOG
        )
        == 0
    )
    assert seen == [(2, root.resolve(), True)]


def test_a_hook_that_raises_rolls_the_whole_import_back(
    tmp_path: Path, _database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _refuse(conn: Any, root: Path) -> None:
        raise RuntimeError("a GI file does not parse")

    _hooked(monkeypatch, _refuse)
    before = _items(_database_url)
    args = parse_db_argv(
        ["import-corpus", "--root", str(_corpus(tmp_path)), "--unlisted", "review"]
    )
    assert run_db_cli(args, LOG) != 0
    assert _items(_database_url) == before


def test_it_is_refused_while_another_holder_has_the_corpus_lease_and_releases_its_own(
    tmp_path: Path, _database_url: str
) -> None:
    from podcast_scraper.db import leases
    from podcast_scraper.db.schema import job_leases

    engine = create_engine(_database_url)
    try:
        leases.acquire(engine, [leases.LeaseRequest(leases.CORPUS, leases.SHARED)], "enricher:1")
        before = _items(_database_url)
        args = parse_db_argv(
            ["import-corpus", "--root", str(_corpus(tmp_path)), "--unlisted", "review"]
        )
        assert run_db_cli(args, LOG) == 1
        assert _items(_database_url) == before
        leases.release(engine, "enricher:1")
        assert run_db_cli(args, LOG) == 0
        with engine.connect() as conn:
            assert conn.execute(select(func.count()).select_from(job_leases)).scalar_one() == 0
    finally:
        leases.release(engine, "enricher:1")
        engine.dispose()


def test_a_missing_root_is_an_error(tmp_path: Path) -> None:
    assert (
        run_db_cli(
            parse_db_argv(
                ["import-corpus", "--root", str(tmp_path / "no"), "--unlisted", "review"]
            ),
            LOG,
        )
        == 1
    )


def _audiences(url: str) -> list[str]:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return list(conn.execute(text("SELECT audience FROM corpus.sources")).scalars())
    finally:
        engine.dispose()


def test_a_new_source_no_spec_names_is_refused_without_unlisted_and_nothing_is_written(
    tmp_path: Path, _database_url: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A restore with no spec would otherwise put every show in review, and every public read
    would come back empty (RFC-138 §2): the import names both ways out and writes nothing."""
    before = _items(_database_url)
    with caplog.at_level(logging.ERROR):
        code = run_db_cli(parse_db_argv(["import-corpus", "--root", str(_corpus(tmp_path))]), LOG)
    assert code == 1
    assert "--feeds-spec" in caplog.text and "--unlisted public|review" in caplog.text
    assert _items(_database_url) == before


#: Prod's spec shape (database, 2026-12-11: 79 plain URLs, 21 mappings with content_type,
#: known_hosts, news, transport and url), with comments, as hand-edited.
_PROD_SHAPED_SPEC = """\
# the operator's feeds
feeds:
  - https://one.example/feed.xml
  - https://two.example/rss  # a comment the stamp keeps
  - url: https://three.example/podcast
    transport: browser
    known_hosts:
      - Ada Host
  - url: https://news.example/rss
    content_type: news_article
    news:
      include_url_pattern: "/articles/"
"""
_PODCAST_URLS = (
    "https://one.example/feed.xml",
    "https://two.example/rss",
    "https://three.example/podcast",
)


def test_a_restore_from_the_stamped_spec_imports_every_show_public_and_refuses_none(
    tmp_path: Path, _database_url: str
) -> None:
    """RFC-138's restore path (database, 2026-12-11): prod's spec states no audience. Stamped
    public, it parses to the same entries plus ``audience``, and ``import-corpus --feeds-spec``
    with it on an empty database writes every show public, with no ``--unlisted``."""
    import yaml

    from podcast_scraper.rss.audience_stamp import stamp_file
    from podcast_scraper.workflow.metadata_generation import generate_feed_id

    spec = tmp_path / "feeds.spec.yaml"
    spec.write_text(_PROD_SHAPED_SPEC, encoding="utf-8")
    before = yaml.safe_load(_PROD_SHAPED_SPEC)
    receipt = stamp_file(spec, "public", dry_run=False)
    assert len(receipt.stamped) == 4 and receipt.kept == []
    after = yaml.safe_load(spec.read_text(encoding="utf-8"))
    as_mappings = [e if isinstance(e, dict) else {"url": e} for e in before["feeds"]]
    assert after == {**before, "feeds": [{**e, "audience": "public"} for e in as_mappings]}
    assert "# a comment the stamp keeps" in spec.read_text(encoding="utf-8")

    meta = tmp_path / "corpus" / "metadata"
    meta.mkdir(parents=True)
    for n, url in enumerate(_PODCAST_URLS):
        doc = {
            "feed": {"feed_id": generate_feed_id(url), "title": f"Show {n}", "url": url},
            "episode": {"episode_id": f"e{n}", "title": f"Episode {n}"},
        }
        (meta / f"e{n}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    root = str(tmp_path / "corpus")
    args = parse_db_argv(["import-corpus", "--root", root, "--feeds-spec", str(spec)])
    assert run_db_cli(args, LOG) == 0
    assert _audiences(_database_url) == ["public"] * len(_PODCAST_URLS)
    assert _items(_database_url) == len(_PODCAST_URLS)


def test_the_unstamped_prod_shaped_spec_is_refused_without_unlisted(
    tmp_path: Path, _database_url: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The same restore from the spec as prod holds it today: every show is new and no entry
    names its audience, so nothing is written (the stamp, or ``--unlisted public``, is needed)."""
    from podcast_scraper.workflow.metadata_generation import generate_feed_id

    spec = tmp_path / "feeds.spec.yaml"
    spec.write_text(_PROD_SHAPED_SPEC, encoding="utf-8")
    meta = tmp_path / "corpus" / "metadata"
    meta.mkdir(parents=True)
    url = _PODCAST_URLS[0]
    doc = {
        "feed": {"feed_id": generate_feed_id(url), "title": "Show", "url": url},
        "episode": {"episode_id": "e0", "title": "Episode"},
    }
    (meta / "e0.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    before = _items(_database_url)
    args = parse_db_argv(
        ["import-corpus", "--root", str(tmp_path / "corpus"), "--feeds-spec", str(spec)]
    )
    with caplog.at_level(logging.ERROR):
        assert run_db_cli(args, LOG) == 1
    assert "no feeds spec entry names its audience" in caplog.text
    assert _items(_database_url) == before


def test_unlisted_review_puts_a_new_source_no_spec_names_in_review(
    tmp_path: Path, _database_url: str
) -> None:
    root = str(_corpus(tmp_path))
    args = parse_db_argv(["import-corpus", "--root", root, "--unlisted", "review"])
    assert run_db_cli(args, LOG) == 0
    assert _audiences(_database_url) == ["review"]


def _chunks(url: str) -> int:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return int(conn.execute(select(func.count()).select_from(search_chunks)).scalar_one())
    finally:
        engine.dispose()


def test_it_writes_the_search_chunks_and_a_dry_run_leaves_none(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.podcast_scraper.db.test_search_chunks_writer import _episode

    _episode(tmp_path)
    before = _chunks(_database_url)
    args = parse_db_argv(
        ["import-corpus", "--root", str(tmp_path), "--dry-run", "--unlisted", "review"]
    )
    assert run_db_cli(args, LOG) == 0
    assert "search chunks: written 1" in capsys.readouterr().out
    assert _chunks(_database_url) == before
    assert (
        run_db_cli(
            parse_db_argv(["import-corpus", "--root", str(tmp_path), "--unlisted", "review"]), LOG
        )
        == 0
    )
    assert "search chunks: written 1" in capsys.readouterr().out
    assert _chunks(_database_url) > before


def test_no_derived_writes_no_groupings_and_build_projections_publishes_one_build(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from podcast_scraper.db.schema import cluster_builds, projection_builds

    args = parse_db_argv(
        ["import-corpus", "--root", str(_corpus(tmp_path)), "--no-derived", "--unlisted", "review"]
    )
    assert run_db_cli(args, LOG) == 0
    assert "groups 0, group_members 0" in capsys.readouterr().out
    engine = create_engine(_database_url)
    try:
        with engine.connect() as conn:
            assert conn.execute(select(func.count()).select_from(cluster_builds)).scalar_one() == 0
        assert run_db_cli(parse_db_argv(["build-projections", "--dry-run"]), LOG) == 0
        assert "projections: would publish build" in capsys.readouterr().out
        with engine.connect() as conn:
            count = select(func.count()).select_from(projection_builds)
            assert conn.execute(count).scalar_one() == 0
        assert run_db_cli(parse_db_argv(["build-projections"]), LOG) == 0
        assert "projections: published build" in capsys.readouterr().out
        with engine.connect() as conn:
            states = conn.execute(select(projection_builds.c.state)).scalars().all()
        assert states == ["published"]
    finally:
        engine.dispose()


def test_it_analyzes_every_table_it_wrote_after_the_commit(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rows a transaction commits have no statistics until ``ANALYZE`` (autovacuum comes later):
    a served KG read planned at 15.9 s on rows=1 estimates after a bulk re-import. Public's own
    import: an installed extension's import steps run statements of their own."""
    args = parse_db_argv(
        ["import-corpus", "--root", str(_corpus(tmp_path)), "--unlisted", "review"]
    )
    with captured_statements() as seen, use_extensions([]):
        assert run_db_cli(args, LOG) == 0
    statements = [sql for sql, _ in seen]
    analyzed = [i for i, sql in enumerate(statements) if sql.startswith("ANALYZE ")]
    last_insert = max(i for i, sql in enumerate(statements) if "INSERT INTO corpus." in sql)
    assert 'ANALYZE "corpus"."content_items"' in [statements[i] for i in analyzed]
    assert min(analyzed) > last_insert
    match = re.search(r"^analyzed: (\d+) tables$", capsys.readouterr().out, re.MULTILINE)
    assert match and int(match.group(1)) == len(analyzed) >= 3
    engine = create_engine(_database_url)
    try:
        with engine.connect() as conn:
            tuples = conn.execute(
                text("SELECT reltuples FROM pg_class WHERE oid = 'corpus.content_items'::regclass")
            ).scalar_one()
    finally:
        engine.dispose()
    assert tuples > 0


def test_a_dry_run_analyzes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = parse_db_argv(
        ["import-corpus", "--root", str(_corpus(tmp_path)), "--dry-run", "--unlisted", "review"]
    )
    with captured_statements() as seen, use_extensions([]):
        assert run_db_cli(args, LOG) == 0
    assert not [sql for sql, _ in seen if sql.startswith("ANALYZE ")]
    assert "analyzed:" not in capsys.readouterr().out


def test_a_role_that_cannot_analyze_refuses_the_import_before_it_commits(
    tmp_path: Path,
    _database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from podcast_scraper.db import analyze

    def refuse(conn: Any, tables: Any) -> None:
        raise analyze.AnalyzeRefused("this role cannot ANALYZE corpus.content_items")

    monkeypatch.setattr(analyze, "require_maintain", refuse)
    before = _items(_database_url)
    assert (
        run_db_cli(
            parse_db_argv(
                ["import-corpus", "--root", str(_corpus(tmp_path)), "--unlisted", "review"]
            ),
            LOG,
        )
        == 1
    )
    assert "this role cannot ANALYZE corpus.content_items" in capsys.readouterr().err
    assert _items(_database_url) == before


def test_require_maintain_names_a_table_the_role_may_not_analyze(_database_url: str) -> None:
    from podcast_scraper.db import analyze

    engine = create_engine(_database_url)
    try:
        with engine.connect() as conn:
            tx = conn.begin()
            analyze.require_maintain(conn, ["content_items"])
            conn.execute(text("CREATE ROLE check_corpus_nomaintain NOLOGIN"))
            conn.execute(text("SET LOCAL ROLE check_corpus_nomaintain"))
            with pytest.raises(analyze.AnalyzeRefused, match="corpus.content_items"):
                analyze.require_maintain(conn, ["content_items"])
            tx.rollback()
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "argv,variable",
    [
        (
            ["import-corpus", "--dry-run", "--unlisted", "review"],
            "PODCAST_DATABASE_PIPELINE_RW_URL",
        ),
        (["import-assets", "--dry-run"], "PODCAST_DATABASE_PIPELINE_RW_URL"),
        (["build-projections", "--dry-run"], "PODCAST_DATABASE_PIPELINE_RW_URL"),
    ],
)
def test_each_corpus_command_connects_as_its_role_never_the_planes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    variable: str,
) -> None:
    """Plan row 22, seam review H4: the plane roles hold nothing in the corpus schema, so a corpus
    command on the plane's URL fails on prod. With only the plane's set, it names the URL it
    needs."""
    monkeypatch.delenv(variable)
    # With migrator's URL set, a command still on it would not fail here.
    monkeypatch.setenv("PODCAST_DATABASE_MIGRATOR_URL", worker_database_url() or "")
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(tmp_path / "assets"))
    if argv[0] == "import-corpus":
        argv = [*argv, "--root", str(tmp_path)]
    if argv[0] == "import-assets":
        argv = [*argv, "--from", str(tmp_path)]
    assert run_db_cli(parse_db_argv(argv), LOG) == 1
    assert variable in capsys.readouterr().err


#: The tables only ``migrator`` may write (infra ``roles.sql``, as database reported it).
_LEDGER_TABLES = re.compile(
    r"\b(alembic_version\w*|schema_history|corpus_migrations|migration_runs|migration_receipts)\b"
)


def test_the_corpus_imports_write_no_ledger_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Plan row 22 H4, traced rather than grepped: import-corpus over the app validation corpus
    (GI, KG, bridges, so the derived hooks run) and import-assets write none of the ledger tables,
    so ``pipeline_rw`` can run them."""
    corpus = Path(__file__).resolve().parents[3] / "fixtures" / "app-validation-corpus" / "v3"
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(tmp_path / "assets"))
    with captured_statements() as seen:
        assert (
            run_db_cli(
                parse_db_argv(["import-corpus", "--root", str(corpus), "--unlisted", "review"]), LOG
            )
            == 0
        )
        run_db_cli(parse_db_argv(["import-assets", "--from", str(corpus)]), LOG)
    out = capsys.readouterr().out
    assert "wrote sources" in out and "items 0," not in out
    writes = [
        sql
        for sql, _ in seen
        if re.match(r"(INSERT|UPDATE|DELETE|TRUNCATE|MERGE|COPY)\b", sql, re.I)
        or re.search(r"\bINTO\b", sql, re.I)
    ]
    assert writes
    assert [sql for sql in writes if _LEDGER_TABLES.search(sql)] == []


def test_seed_enrichment_inputs_seeds_an_imported_build_once_and_a_dry_run_writes_nothing(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The cut-over's step after the imports (plan row 24, item 7): each published build's inputs
    map, so the first nightly over rows re-runs only what changed."""
    from tests.unit.podcast_scraper.db.test_db_enrichment_rows import _episode_output, _INPUTS
    from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus as _enriched

    _enriched(tmp_path)
    _episode_output(tmp_path, 1)
    assert (
        run_db_cli(
            parse_db_argv(["import-corpus", "--root", str(tmp_path), "--unlisted", "review"]), LOG
        )
        == 0
    )
    capsys.readouterr()

    def stored() -> Any:
        engine = create_engine(_database_url)
        try:
            with engine.connect() as conn:
                return conn.execute(
                    text("SELECT value FROM corpus.corpus_meta WHERE key = :k"), {"k": _INPUTS}
                ).scalar_one_or_none()
        finally:
            engine.dispose()

    assert run_db_cli(parse_db_argv(["seed-enrichment-inputs", "--dry-run"]), LOG) == 0
    assert capsys.readouterr().out == "enrichment inputs: would seed episode_note 1\n"
    assert stored() is None
    assert run_db_cli(parse_db_argv(["seed-enrichment-inputs"]), LOG) == 0
    assert capsys.readouterr().out == "enrichment inputs: seeded episode_note 1\n"
    assert list(stored()["fingerprints"]) == ["ep-1"]
    assert run_db_cli(parse_db_argv(["seed-enrichment-inputs"]), LOG) == 0
    assert capsys.readouterr().out == "enrichment inputs: seeded nothing\n"


def test_seed_enrichment_inputs_replace_overwrites_a_seeded_map_and_its_dry_run_names_it(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Database, 2026-12-02: a cut-over retry after an earlier seed re-seeds with ``--replace``,
    and its dry run names each map it would overwrite and the build that map is for."""
    from tests.unit.podcast_scraper.db.test_db_enrichment_rows import _episode_output, _INPUTS
    from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus as _enriched

    _enriched(tmp_path)
    _episode_output(tmp_path, 1)
    assert (
        run_db_cli(
            parse_db_argv(["import-corpus", "--root", str(tmp_path), "--unlisted", "review"]), LOG
        )
        == 0
    )
    assert run_db_cli(parse_db_argv(["seed-enrichment-inputs"]), LOG) == 0
    capsys.readouterr()
    engine = create_engine(_database_url)
    try:
        with engine.begin() as conn:
            seeded = conn.execute(
                text("SELECT value FROM corpus.corpus_meta WHERE key = :k"), {"k": _INPUTS}
            ).scalar_one()
            conn.execute(
                text("UPDATE corpus.corpus_meta SET value = CAST(:v AS jsonb) WHERE key = :k"),
                {"k": _INPUTS, "v": json.dumps({**seeded, "fingerprints": {}})},
            )
        build = seeded["build_id"]

        def stored() -> Any:
            with engine.connect() as conn:
                return conn.execute(
                    text("SELECT value FROM corpus.corpus_meta WHERE key = :k"), {"k": _INPUTS}
                ).scalar_one()

        argv = ["seed-enrichment-inputs", "--replace", "--dry-run"]
        assert run_db_cli(parse_db_argv(argv), LOG) == 0
        assert capsys.readouterr().out == (
            "enrichment inputs: would seed episode_note 1"
            f" (would overwrite its map of build {build})\n"
        )
        assert stored()["fingerprints"] == {}
        assert run_db_cli(parse_db_argv(["seed-enrichment-inputs", "--replace"]), LOG) == 0
        assert capsys.readouterr().out == (
            f"enrichment inputs: seeded episode_note 1 (overwrote its map of build {build})\n"
        )
        assert stored() == seeded
    finally:
        engine.dispose()
