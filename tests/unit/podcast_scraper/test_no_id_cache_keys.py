"""No cache keyed on ``id()`` of a value a call handed back (database's stall plan, 2026-12-22).

The player-api stall of 2026-12-22: a module-level dict keyed on ``id()`` of the list
``cached_served_items`` returned. That list was new on every listener call, so the key never
matched and every read rebuilt the index. ``id()`` is only as stable as the object it names.

This walks ``src/`` and fails on ``id(...)`` used as a key of a module-level dict (subscript,
``get``, ``setdefault``, ``pop``, ``in``) or inside a ``perf_cache`` call's key or token. A site
that needs one is listed in :data:`ALLOWED` with the reason the object is the same one on every
read; ``tests/integration/server/test_cache_key_stability.py`` checks those reads return the same
object.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterator

import pytest

pytestmark = pytest.mark.unit

_SRC = Path(__file__).resolve().parents[3] / "src"

#: ``(path under src, dict name) -> why the keyed object is one object per corpus generation``.
ALLOWED = {
    ("podcast_scraper/search/corpus_search.py", "_SCOPES_BY_PATH_MAP"): (
        "keys cached_episode_gi_paths' map: perf_cache's own value (rows_episode_gi, or the files'"
        " search_episode_gi_paths), stored beside it and compared with `is`"
    ),
    ("podcast_scraper/search/corpus_search.py", "_VISIBLE_BY_PATH_MAP"): (
        "the same map as _SCOPES_BY_PATH_MAP, stored beside it and compared with `is`"
    ),
    ("podcast_scraper/search/episode_gi.py", "_GROUPS"): (
        "keys corpus_search._speaker_id_map's map, perf_cache's own value (search_speaker_id_map),"
        " stored beside it and compared with `is`"
    ),
}

_PERF_CACHE_CALLS = {"get_or_compute", "cache_peek"}
_DICT_METHODS = {"get", "setdefault", "pop"}


def _has_id_call(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "id"
        for n in ast.walk(node)
    )


def _module_dicts(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for stmt in tree.body:
        targets: list[ast.expr] = []
        value = None
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        is_dict = isinstance(value, ast.Dict) or (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id in {"dict", "OrderedDict", "WeakValueDictionary"}
        )
        if is_dict:
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def _findings(path: Path, rel: str) -> Iterator[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    dicts = _module_dicts(tree)
    for node in ast.walk(tree):
        name = None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id in dicts and _has_id_call(node.slice):
                name = node.value.id
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            if (
                node.func.attr in _DICT_METHODS
                and isinstance(owner, ast.Name)
                and owner.id in dicts
                and node.args
                and _has_id_call(node.args[0])
            ):
                name = owner.id
            elif node.func.attr in _PERF_CACHE_CALLS and any(
                _has_id_call(a) for a in node.args[1:3]
            ):
                name = f"perf_cache.{node.func.attr}"
        elif isinstance(node, ast.Compare) and _has_id_call(node.left):
            for op, right in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, ast.Name):
                    if right.id in dicts:
                        name = right.id
        if name is not None and (rel, name) not in ALLOWED:
            yield f"{rel}:{node.lineno}: id() as a key of {name}"


def test_no_cache_is_keyed_on_the_id_of_a_returned_value() -> None:
    found = [
        finding
        for path in sorted(_SRC.rglob("*.py"))
        for finding in _findings(path, path.relative_to(_SRC).as_posix())
    ]
    assert found == []


def test_every_allowed_site_still_exists() -> None:
    for rel, name in ALLOWED:
        assert name in _module_dicts(ast.parse((_SRC / rel).read_text(encoding="utf-8"))), (
            rel,
            name,
        )


def test_the_lint_finds_the_shape_that_stalled_player_api(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(
        "_SUBJECTS = {}\n"
        "def subjects(items):\n"
        "    hit = _SUBJECTS.get(id(items))\n"
        "    if hit is None:\n"
        "        hit = _SUBJECTS[id(items)] = build(items)\n"
        "    return hit\n"
        "def token(items):\n"
        "    return perf_cache.get_or_compute('ns', id(items), 1.0, build)\n",
        encoding="utf-8",
    )
    assert sorted(_findings(sample, "sample.py")) == [
        "sample.py:3: id() as a key of _SUBJECTS",
        "sample.py:5: id() as a key of _SUBJECTS",
        "sample.py:8: id() as a key of perf_cache.get_or_compute",
    ]
