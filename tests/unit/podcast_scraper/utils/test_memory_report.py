"""Batch 5 row 45: the pipeline parent's memory, read from /proc, never raising.

The nightly's parent held 983 MiB beside the index subprocess in one 2560m memcg (prod, 12-29),
and the code does not say what. The report reads RssAnon and the resident size of the torch,
pyarrow and lancedb mappings, so prod's next night says how much is libraries and how much the
release before the spawn gives back.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.utils import memory

pytestmark = pytest.mark.unit

STATUS = """Name:\tpython
VmRSS:\t 1006592 kB
RssAnon:\t  1006592 kB
RssFile:\t   51200 kB
"""

SMAPS = """\
7f0000000000-7f0000100000 r-xp 00000000 08:01 1 /venv/site-packages/torch/lib/libtorch_cpu.so
Size:             204800 kB
Rss:              153600 kB
Pss:              153600 kB
7f0000100000-7f0000200000 r--p 00000000 08:01 2 /venv/site-packages/torch.libs/libgomp-a34b3233.so.1
Size:               1024 kB
Rss:                1024 kB
7f0000200000-7f0000300000 r-xp 00000000 08:01 3 /venv/site-packages/pyarrow/libarrow.so.2000
Size:              40960 kB
Rss:               30720 kB
7f0000300000-7f0000400000 r-xp 00000000 08:01 4 /venv/site-packages/lancedb/_lancedb.abi3.so
Size:              81920 kB
Rss:               10240 kB
7f0000400000-7f0000500000 rw-p 00000000 00:00 0
Size:             512000 kB
Rss:              500000 kB
7f0000500000-7f0000600000 r-xp 00000000 08:01 5 /venv/site-packages/not_torch/x.so
Size:               2048 kB
Rss:                2048 kB
"""


def _proc(tmp_path: Path, status: str = STATUS, smaps: str = SMAPS) -> tuple[Path, Path]:
    (tmp_path / "status").write_text(status, encoding="utf-8")
    (tmp_path / "smaps").write_text(smaps, encoding="utf-8")
    return tmp_path / "status", tmp_path / "smaps"


def test_the_report_reads_rss_anon_and_each_librarys_mappings(tmp_path: Path) -> None:
    status, smaps = _proc(tmp_path)
    report = memory.memory_report(status_path=status, smaps_path=smaps)
    assert report == {"rss_anon": 983, "torch": 151, "pyarrow": 30, "lancedb": 10}


def test_unreadable_proc_files_give_none_and_never_raise(tmp_path: Path) -> None:
    report = memory.memory_report(
        status_path=tmp_path / "missing-status", smaps_path=tmp_path / "missing-smaps"
    )
    assert report == {"rss_anon": None, "torch": None, "pyarrow": None, "lancedb": None}


def test_a_garbled_line_is_skipped(tmp_path: Path) -> None:
    status, smaps = _proc(
        tmp_path,
        status="RssAnon:\tnot-a-number kB\n",
        smaps=SMAPS.replace("Rss:              153600 kB", "Rss: lots"),
    )
    report = memory.memory_report(status_path=status, smaps_path=smaps)
    assert report["rss_anon"] is None
    assert report["torch"] == 1 and report["pyarrow"] == 30


def test_the_line_names_every_part_and_says_unknown_for_a_missing_one() -> None:
    line = memory.format_memory_report(
        {"rss_anon": 983, "torch": 151, "pyarrow": None, "lancedb": 10}
    )
    assert line == "RssAnon 983 MiB; mapped: torch 151 MiB, pyarrow unknown, lancedb 10 MiB"
