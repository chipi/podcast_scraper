"""A search's activity row, and which engine writes it (``db/search_queries.py``)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterator, Optional

import pytest
from sqlalchemy.dialects import postgresql

from podcast_scraper.db import engines, search_queries
from podcast_scraper.db.corpus_writer import ENV_STRICT

pytestmark = pytest.mark.unit

AT = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


class _Engine:
    """Records the statements run in its transactions; ``refuse`` raises as a missing grant does."""

    def __init__(self, refuse: Optional[Exception] = None) -> None:
        self.statements: list[Any] = []
        self.refuse = refuse

    def begin(self) -> "_Engine":
        return self

    def __enter__(self) -> "_Engine":
        if self.refuse is not None:
            raise self.refuse
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def execute(self, statement: Any) -> None:
        self.statements.append(statement)


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """The pipeline and plane engines as fakes; each test says which of them is configured."""
    pipeline, plane = _Engine(), _Engine()
    state: dict[str, Any] = {"pipeline": pipeline, "plane": plane, "has_pipeline": False}
    monkeypatch.setattr(search_queries, "pipeline_is_configured", lambda: state["has_pipeline"])
    monkeypatch.setattr(engines, "pipeline_rw_engine", lambda: state["pipeline"])
    monkeypatch.setattr(engines, "rw_engine", lambda: state["plane"])
    monkeypatch.setattr(engines, "engines_open", lambda: False)
    search_queries.QUERY_ROWS.clear()
    yield state
    search_queries.QUERY_ROWS.clear()


def _table(statement: Any) -> str:
    return str(statement.table.fullname)


def test_the_pipeline_engine_writes_the_row_when_it_is_configured(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    wired["has_pipeline"] = True
    monkeypatch.setattr(engines, "engines_open", lambda: True)
    assert search_queries.record_query("semantic", AT) == "written"
    assert [_table(s) for s in wired["pipeline"].statements] == ["corpus.search_queries"]
    assert wired["plane"].statements == []


def test_without_the_pipeline_engine_the_apis_own_engine_writes_the_row(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The player and operator apis: player_rw / operator_rw hold INSERT on this one table.
    monkeypatch.setattr(engines, "engines_open", lambda: True)
    assert search_queries.record_query("semantic", AT) == "written"
    assert [_table(s) for s in wired["plane"].statements] == ["corpus.search_queries"]
    assert wired["pipeline"].statements == []


def test_with_neither_engine_the_row_is_not_configured(wired: dict[str, Any]) -> None:
    assert search_queries.record_query("semantic", AT) == "not_configured"
    assert wired["pipeline"].statements == wired["plane"].statements == []
    assert search_queries.QUERY_ROWS["not_configured"] == 1


def test_a_refused_insert_on_the_apis_engine_is_counted_and_never_raised(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_STRICT, "1")
    monkeypatch.setattr(engines, "engines_open", lambda: True)
    wired["plane"] = _Engine(refuse=PermissionError("permission denied for table search_queries"))
    assert search_queries.record_query("semantic", AT) == "failed"
    assert search_queries.QUERY_ROWS["failed"] == 1


def test_the_insert_asks_for_no_returning(wired: dict[str, Any]) -> None:
    # player_rw and operator_rw hold INSERT on the table and no SELECT, so Postgres refuses a
    # RETURNING (infra's probe on the rehearsal database, 2026-12-05). The test database's role may
    # hold more than INSERT, so only the compiled statement can show it.
    wired["has_pipeline"] = True
    assert search_queries.record_query("semantic", AT) == "written"
    [statement] = wired["pipeline"].statements
    sql = str(statement.compile(dialect=postgresql.dialect()))
    assert sql.startswith("INSERT INTO corpus.search_queries")
    assert "RETURNING" not in sql.upper()
