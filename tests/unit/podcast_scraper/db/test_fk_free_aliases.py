"""The readers alias foreign-key-free copies (``db/fk_free.py``): no listener registrations, the
same SQL, and no implicit join, which a copy cannot resolve."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from sqlalchemy import exists, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.event import registry
from sqlalchemy.exc import NoForeignKeysError

from podcast_scraper.db import fk_free as fk_free_module
from podcast_scraper.db.fk_free import fk_free
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    entities,
    item_entities,
    metadata,
)

pytestmark = [pytest.mark.unit]

_SRC = Path(fk_free_module.__file__).parent
#: The modules that alias the copies.
_USERS = ("graph.py", "intents.py")
#: Positional arguments a join needs to carry its onclause.
_WITH_ONCLAUSE = {"join": 2, "outerjoin": 2, "join_from": 3}
_TABLES = sorted(
    [*metadata.tables.values(), *corpus_metadata.tables.values()], key=lambda t: t.fullname
)


def _joins_without_onclause(source: str) -> Iterator[str]:
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
        if name not in _WITH_ONCLAUSE:
            continue
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Constant):
            continue  # "sep".join(...)
        needed = _WITH_ONCLAUSE[name] + (1 if isinstance(f, ast.Name) else 0)
        if len(node.args) >= needed or any(k.arg == "onclause" for k in node.keywords):
            continue
        yield f"line {node.lineno}: {ast.unparse(node)[:100]}"


@pytest.mark.parametrize("module", _USERS)
def test_every_join_names_its_onclause(module: str) -> None:
    found = list(_joins_without_onclause((_SRC / module).read_text(encoding="utf-8")))
    assert found == []


def test_the_check_finds_an_implicit_join() -> None:
    found = list(
        _joins_without_onclause(
            "a.join(b)\nb.outerjoin(c)\njoin(a, b)\nselect(x).join_from(a, b)\n"
            "a.join(b, on)\njoin(a, b, on)\n', '.join(x)\na.join(b, onclause=on)\n"
        )
    )
    assert [f.split(":")[0] for f in found] == ["line 1", "line 2", "line 3", "line 4"]


def test_an_implicit_join_on_a_copy_raises() -> None:
    with pytest.raises(NoForeignKeysError):
        select(fk_free(item_entities).alias().c.item_id).select_from(
            fk_free(item_entities).alias().join(fk_free(entities).alias())
        ).compile(dialect=postgresql.dialect())


def _registered_by(build: Callable[[], Any], monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []
    real = registry._stored_in_collection

    def counting(event_key: Any, owner: Any) -> Any:
        seen.append(event_key.identifier)
        return real(event_key, owner)

    with monkeypatch.context() as m:
        m.setattr(registry, "_stored_in_collection", counting)
        list(build().c)
    return seen


@pytest.mark.parametrize("table", _TABLES)
def test_aliasing_a_copy_registers_no_listener(table: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Per alias. Building the copy once may register (a ``Boolean`` column's type does)."""
    copy = fk_free(table)
    assert _registered_by(copy.alias, monkeypatch) == []


def test_aliasing_the_table_itself_registers() -> None:
    """What the copies are for: the check above would see an original's alias register."""
    with pytest.MonkeyPatch.context() as m:
        assert _registered_by(item_entities.alias, m) != []


@pytest.mark.parametrize("table", _TABLES)
def test_a_copy_keeps_the_name_schema_keys_and_types(table: Any) -> None:
    copy = fk_free(table)
    assert (copy.name, copy.schema) == (table.name, table.schema)
    assert [(c.key, c.name, repr(c.type), c.primary_key) for c in copy.c] == [
        (c.key, c.name, repr(c.type), c.primary_key) for c in table.c
    ]
    assert not copy.foreign_keys
    assert fk_free(table) is copy
    assert fk_free(copy) is copy


def test_a_query_over_a_copy_renders_the_same_sql() -> None:
    def query(source: Any) -> str:
        a = source.alias()
        q = select(content_items.c.item_id).where(
            exists().where(a.c.item_id == content_items.c.item_id, a.c.served == 1)
        )
        return str(q.compile(dialect=postgresql.dialect()))

    assert query(fk_free(content_items)) == query(content_items)


def test_anything_not_a_table_passes_through() -> None:
    sub = select(entities.c.entity_id).subquery()
    assert fk_free(sub) is sub
