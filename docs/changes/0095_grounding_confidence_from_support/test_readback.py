"""§10's read-back of 0095's index rows: by each row's ``source_id`` (the insight's natural id), the
index's ``insights`` table holds the list's value. A fixture LanceDB table, no database.

    env PYTHONPATH=<public wt>/src:<this dir> python -m pytest test_readback.py
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

pytest.importorskip("lancedb")

from readback import check, main  # noqa: E402

from podcast_scraper.search.backends.lancedb_backend import _insight_schema  # noqa: E402

_DIM = 4


def _index(tmp_path: Path, rows: dict) -> Path:
    import lancedb
    import pyarrow as pa

    lance = tmp_path / "lance"
    schema = _insight_schema(_DIM)
    table: Dict[str, List[Any]] = {name: [] for name in schema.names}
    for n, (source_id, confidence) in enumerate(rows.items()):
        for name in schema.names:
            table[name].append(None)
        table["id"][-1] = f"insight:scope:{n}"
        table["text"][-1] = "A claim."
        table["embedding"][-1] = [0.0] * _DIM
        table["confidence"][-1] = confidence
        table["source_id"][-1] = source_id
    lancedb.connect(str(lance)).create_table("insights", pa.table(table, schema=schema))
    return lance


def _list(tmp_path: Path) -> Path:
    doc = {
        "insights": [
            {"insight": "insight:a", "before": 0.94, "after": 0.91, "index_row": True},
            {"insight": "insight:b", "before": 0.9, "after": 0.85, "index_row": True},
            {"insight": "insight:u", "before": 0.75, "after": None, "index_row": False},
        ]
    }
    path = tmp_path / "list.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_rows_holding_the_lists_after_pass(tmp_path: Path) -> None:
    lance = _index(tmp_path, {"insight:a": 0.91, "insight:b": 0.85, "insight:z": 0.5})
    result = check(lance, _list(tmp_path), "after")
    assert result == {"population": 2, "mismatches": [], "missing": [], "unexpected": []}


def test_a_row_still_holding_the_old_value_is_a_mismatch(tmp_path: Path) -> None:
    lance = _index(tmp_path, {"insight:a": 0.94, "insight:b": 0.85})
    result = check(lance, _list(tmp_path), "after")
    assert result["mismatches"] == [["insight:a", 0.94, 0.91]]


def test_the_before_side_reads_the_lists_before(tmp_path: Path) -> None:
    lance = _index(tmp_path, {"insight:a": 0.94, "insight:b": 0.9})
    assert check(lance, _list(tmp_path), "before")["mismatches"] == []


def test_a_listed_row_that_is_gone_and_a_row_for_the_unindexed_insight_are_reported(
    tmp_path: Path,
) -> None:
    lance = _index(tmp_path, {"insight:b": 0.85, "insight:u": 0.75})
    result = check(lance, _list(tmp_path), "after")
    assert result["missing"] == ["insight:a"]
    assert result["unexpected"] == ["insight:u"]


def test_the_command_exits_1_on_any_finding_and_0_when_clean(tmp_path: Path, capsys) -> None:
    good = _index(tmp_path / "g", {"insight:a": 0.91, "insight:b": 0.85})
    bad = _index(tmp_path / "b", {"insight:a": 0.94, "insight:b": 0.85})
    listed = _list(tmp_path)
    assert main([str(good), str(listed), "after"]) == 0
    assert main([str(bad), str(listed), "after"]) == 1
    assert "READBACK FAIL" in capsys.readouterr().out
