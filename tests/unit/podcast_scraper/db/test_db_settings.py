"""Database settings from the environment (ADR-169)."""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.db.settings import (
    assets_root,
    corpus_is_configured,
    CorpusSettings,
    DatabaseNotConfigured,
    DatabaseSettings,
    is_configured,
    normalize_url,
    pipeline_is_configured,
    PipelineSettings,
)


def test_no_url_is_a_clear_error_naming_the_test_database() -> None:
    with pytest.raises(DatabaseNotConfigured) as err:
        DatabaseSettings.from_env({})
    message = str(err.value)
    assert "PODCAST_DATABASE_URL" in message
    assert "make test-db-up" in message


def test_ro_defaults_to_rw_and_plane_to_player() -> None:
    s = DatabaseSettings.from_env({"PODCAST_DATABASE_URL": "postgresql://u:p@h/db"})
    assert s.rw_url == s.ro_url == "postgresql+psycopg://u:p@h/db"
    assert s.plane == "player"


def test_ro_url_and_operator_plane() -> None:
    s = DatabaseSettings.from_env(
        {
            "PODCAST_DATABASE_URL": "postgresql://u:p@h/db",
            "PODCAST_DATABASE_RO_URL": "postgres://r:p@replica/db",
            "PODCAST_DB_PLANE": "operator",
        }
    )
    assert s.ro_url == "postgresql+psycopg://r:p@replica/db"
    assert s.plane == "operator"


def test_an_unknown_plane_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown plane"):
        DatabaseSettings.from_env(
            {"PODCAST_DATABASE_URL": "postgresql://u:p@h/db", "PODCAST_DB_PLANE": "corpus"}
        )


def test_a_driver_qualified_url_is_left_alone() -> None:
    assert normalize_url("postgresql+psycopg://u@h/db") == "postgresql+psycopg://u@h/db"


def test_docker_exec_without_the_shim_reads_the_secret_files(tmp_path: Path) -> None:
    """`docker exec` skips the image's secrets shim; the files are there, the variables are not."""
    (tmp_path / "podcast_database_url").write_text("postgresql://u:p@h/db\n", encoding="utf-8")
    (tmp_path / "podcast_database_ro_url").write_text("postgresql://r:p@h/db", encoding="utf-8")
    s = DatabaseSettings.from_env({"SECRETS_DIR": str(tmp_path)})
    assert s.rw_url == "postgresql+psycopg://u:p@h/db"
    assert s.ro_url == "postgresql+psycopg://r:p@h/db"


def test_the_variable_wins_over_the_secret_file(tmp_path: Path) -> None:
    (tmp_path / "podcast_database_url").write_text("postgresql://file@h/db", encoding="utf-8")
    s = DatabaseSettings.from_env(
        {"SECRETS_DIR": str(tmp_path), "PODCAST_DATABASE_URL": "postgresql://env@h/db"}
    )
    assert s.rw_url == "postgresql+psycopg://env@h/db"


def test_no_variable_and_no_secret_file_is_still_the_clear_error(tmp_path: Path) -> None:
    with pytest.raises(DatabaseNotConfigured):
        DatabaseSettings.from_env({"SECRETS_DIR": str(tmp_path)})


def test_is_configured_sees_the_secret_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PODCAST_DATABASE_URL", raising=False)
    monkeypatch.setenv("SECRETS_DIR", str(tmp_path))
    assert not is_configured()
    (tmp_path / "podcast_database_url").write_text("postgresql://u@h/db", encoding="utf-8")
    assert is_configured()


_URL = {"PODCAST_DATABASE_URL": "postgresql://u@h/db"}


def test_connection_settings_default_to_the_documented_values() -> None:
    cfg = DatabaseSettings.from_env(_URL)
    assert (cfg.statement_timeout_ms, cfg.idle_tx_timeout_ms) == (15_000, 60_000)
    assert (cfg.pool_size, cfg.max_overflow, cfg.pool_timeout_s) == (5, 5, 10.0)
    assert cfg.prepare_threshold == 5


def test_connection_settings_read_the_environment() -> None:
    cfg = DatabaseSettings.from_env(
        {
            **_URL,
            "PODCAST_DB_STATEMENT_TIMEOUT_MS": "2500",
            "PODCAST_DB_IDLE_TX_TIMEOUT_MS": "0",
            "PODCAST_DB_POOL_SIZE": "8",
            "PODCAST_DB_MAX_OVERFLOW": "0",
            "PODCAST_DB_POOL_TIMEOUT_S": "2.5",
            "PODCAST_DB_PREPARE_THRESHOLD": "None",
        }
    )
    assert (cfg.statement_timeout_ms, cfg.idle_tx_timeout_ms) == (2500, 0)
    assert (cfg.pool_size, cfg.max_overflow, cfg.pool_timeout_s) == (8, 0, 2.5)
    assert cfg.prepare_threshold is None


@pytest.mark.parametrize(
    "name,value",
    [
        ("PODCAST_DB_STATEMENT_TIMEOUT_MS", "-1"),
        ("PODCAST_DB_STATEMENT_TIMEOUT_MS", "fast"),
        ("PODCAST_DB_IDLE_TX_TIMEOUT_MS", "1.5"),
        ("PODCAST_DB_POOL_SIZE", "0"),
        ("PODCAST_DB_MAX_OVERFLOW", "-2"),
        ("PODCAST_DB_POOL_TIMEOUT_S", "0"),
        ("PODCAST_DB_POOL_TIMEOUT_S", "soon"),
        ("PODCAST_DB_PREPARE_THRESHOLD", "-1"),
        ("PODCAST_DB_PREPARE_THRESHOLD", "off"),
    ],
)
def test_a_bad_connection_setting_is_refused_naming_the_variable(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        DatabaseSettings.from_env({**_URL, name: value})


_CORPUS = {"PODCAST_DATABASE_CORPUS_RO_URL": "postgresql://corpus_ro@h/db"}


def test_no_corpus_url_is_a_clear_error_naming_the_variable() -> None:
    with pytest.raises(DatabaseNotConfigured, match="PODCAST_DATABASE_CORPUS_RO_URL"):
        CorpusSettings.from_env(_URL)


def test_corpus_settings_default_to_5s_and_never_take_the_planes_timeout_or_pool() -> None:
    cfg = CorpusSettings.from_env(
        {
            **_URL,
            **_CORPUS,
            "PODCAST_DB_STATEMENT_TIMEOUT_MS": "15000",
            "PODCAST_DB_POOL_SIZE": "8",
            "PODCAST_DB_MAX_OVERFLOW": "8",
        }
    )
    assert cfg.url == "postgresql+psycopg://corpus_ro@h/db"
    assert (cfg.statement_timeout_ms, cfg.pool_size, cfg.max_overflow) == (5000, 2, 2)


def test_corpus_settings_read_their_own_variables() -> None:
    cfg = CorpusSettings.from_env(
        {
            **_CORPUS,
            "PODCAST_DB_CORPUS_STATEMENT_TIMEOUT_MS": "3000",
            "PODCAST_DB_CORPUS_POOL_SIZE": "3",
            "PODCAST_DB_CORPUS_MAX_OVERFLOW": "0",
        }
    )
    assert (cfg.statement_timeout_ms, cfg.pool_size, cfg.max_overflow) == (3000, 3, 0)


@pytest.mark.parametrize(
    "name,value",
    [
        ("PODCAST_DB_CORPUS_STATEMENT_TIMEOUT_MS", "-1"),
        ("PODCAST_DB_CORPUS_POOL_SIZE", "0"),
        ("PODCAST_DB_CORPUS_MAX_OVERFLOW", "x"),
    ],
)
def test_a_bad_corpus_setting_is_refused_naming_the_variable(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        CorpusSettings.from_env({**_CORPUS, name: value})


def test_corpus_is_configured_reads_its_own_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECRETS_DIR", "/nonexistent")
    monkeypatch.delenv("PODCAST_DATABASE_CORPUS_RO_URL", raising=False)
    assert not corpus_is_configured()
    monkeypatch.setenv("PODCAST_DATABASE_CORPUS_RO_URL", "postgresql://corpus_ro@h/db")
    assert corpus_is_configured()


_PIPELINE = {"PODCAST_DATABASE_PIPELINE_RW_URL": "postgresql://pipeline_rw@h/db"}


def test_no_pipeline_url_is_a_clear_error_naming_the_variable() -> None:
    with pytest.raises(DatabaseNotConfigured, match="PODCAST_DATABASE_PIPELINE_RW_URL"):
        PipelineSettings.from_env(_URL)


def test_pipeline_settings_default_to_no_timeout_and_1_plus_1_never_the_planes() -> None:
    cfg = PipelineSettings.from_env(
        {
            **_URL,
            **_PIPELINE,
            "PODCAST_DB_STATEMENT_TIMEOUT_MS": "15000",
            "PODCAST_DB_POOL_SIZE": "8",
            "PODCAST_DB_MAX_OVERFLOW": "8",
        }
    )
    assert cfg.url == "postgresql+psycopg://pipeline_rw@h/db"
    assert (cfg.statement_timeout_ms, cfg.pool_size, cfg.max_overflow) == (0, 1, 1)
    assert cfg.idle_tx_timeout_ms == 60_000


def test_pipeline_settings_read_their_own_pool_variables() -> None:
    cfg = PipelineSettings.from_env(
        {
            **_PIPELINE,
            "PODCAST_DB_PIPELINE_POOL_SIZE": "2",
            "PODCAST_DB_PIPELINE_MAX_OVERFLOW": "0",
        }
    )
    assert (cfg.pool_size, cfg.max_overflow) == (2, 0)


@pytest.mark.parametrize(
    "name,value",
    [("PODCAST_DB_PIPELINE_POOL_SIZE", "0"), ("PODCAST_DB_PIPELINE_MAX_OVERFLOW", "x")],
)
def test_a_bad_pipeline_setting_is_refused_naming_the_variable(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        PipelineSettings.from_env({**_PIPELINE, name: value})


def test_pipeline_is_configured_reads_its_own_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECRETS_DIR", "/nonexistent")
    monkeypatch.delenv("PODCAST_DATABASE_PIPELINE_RW_URL", raising=False)
    assert not pipeline_is_configured()
    monkeypatch.setenv("PODCAST_DATABASE_PIPELINE_RW_URL", "postgresql://pipeline_rw@h/db")
    assert pipeline_is_configured()


def test_the_assets_root_is_unset_or_absolute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PODCAST_ASSETS_ROOT", raising=False)
    assert assets_root() is None
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", "  ")
    assert assets_root() is None
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", "/srv/assets")
    assert assets_root() == Path("/srv/assets")
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", "assets")
    with pytest.raises(ValueError, match="PODCAST_ASSETS_ROOT"):
        assets_root()
