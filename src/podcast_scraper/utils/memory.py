"""Hand memory a corpus-wide build freed back to the operating system, and say how much a process
holds."""

from __future__ import annotations

import ctypes
import ctypes.util
import gc
import logging
import re
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

_libc = None

#: The libraries whose mappings the report sizes: a mapping counts when a directory in its path is
#: the package (``site-packages/torch/lib/...``) or its bundled libs (``torch.libs``).
MAPPED_LIBRARIES = ("torch", "pyarrow", "lancedb")
_MAPPING_HEADER = re.compile(r"^[0-9a-f]+-[0-9a-f]+ ")
_PROC_STATUS = Path("/proc/self/status")
_PROC_SMAPS = Path("/proc/self/smaps")


def _kib(line: str) -> Optional[int]:
    parts = line.split()
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def _rss_anon_kib(status_path: Path) -> Optional[int]:
    try:
        with status_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("RssAnon:"):
                    return _kib(line)
    except OSError:
        return None
    return None


def _library(path: str) -> Optional[str]:
    parts = path.split("/")
    for lib in MAPPED_LIBRARIES:
        if lib in parts or f"{lib}.libs" in parts:
            return lib
    return None


def _mapped_kib(smaps_path: Path) -> Optional[Dict[str, int]]:
    totals = {lib: 0 for lib in MAPPED_LIBRARIES}
    current: Optional[str] = None
    try:
        with smaps_path.open(encoding="utf-8") as fh:
            for line in fh:
                if _MAPPING_HEADER.match(line):
                    fields = line.split(maxsplit=5)
                    current = _library(fields[5].strip()) if len(fields) == 6 else None
                elif current is not None and line.startswith("Rss:"):
                    totals[current] += _kib(line) or 0
    except OSError:
        return None
    return totals


def memory_report(
    *, status_path: Path = _PROC_STATUS, smaps_path: Path = _PROC_SMAPS
) -> Dict[str, Optional[int]]:
    """This process's anonymous resident memory and the resident size of each library in
    :data:`MAPPED_LIBRARIES`, in MiB; ``None`` for what /proc does not give. Never raises."""
    anon = _rss_anon_kib(status_path)
    mapped = _mapped_kib(smaps_path)
    report: Dict[str, Optional[int]] = {"rss_anon": None if anon is None else anon // 1024}
    for lib in MAPPED_LIBRARIES:
        report[lib] = None if mapped is None else mapped[lib] // 1024
    return report


def format_memory_report(report: Dict[str, Optional[int]]) -> str:
    """``RssAnon 983 MiB; mapped: torch 151 MiB, pyarrow 30 MiB, lancedb 10 MiB``."""

    def size(value: Optional[int]) -> str:
        return "unknown" if value is None else f"{value} MiB"

    mapped = ", ".join(f"{lib} {size(report.get(lib))}" for lib in MAPPED_LIBRARIES)
    return f"RssAnon {size(report.get('rss_anon'))}; mapped: {mapped}"


def _log_memory(when: str) -> None:
    try:
        line = format_memory_report(memory_report())
    except Exception as exc:  # noqa: BLE001 - a report must never stop what it reports on
        logger.info("parent memory unknown %s: %s", when, exc)
        return
    logger.info("parent memory %s: %s", when, line)


def release_before_child(what: str) -> None:
    """Before a child that shares this process's memory cgroup: log the memory, collect and
    trim, log it again (batch 5 row 45: the nightly's parent held 983 MiB beside the index child
    in one 2560m memcg, prod 12-29). The two lines say what was resident and what came back."""
    _log_memory(f"before the {what}")
    gc.collect()
    release_freed_memory()
    _log_memory(f"after gc and malloc_trim, before the {what}")


def release_freed_memory() -> None:
    """Ask glibc to return free heap pages to the OS (``malloc_trim``); a no-op elsewhere.

    A corpus-wide build (the entity registry, the corpus graph) allocates and frees gigabytes, and
    glibc keeps the freed pages in the process: the MCP server held about 2 GB at idle on prod
    (2026-11-08). On a prod snapshot, trimming after the registry build took the process from
    4,089 to 2,733 MiB resident with the same live objects.
    """
    global _libc
    try:
        if _libc is None:
            name = ctypes.util.find_library("c")
            if not name:
                return
            _libc = ctypes.CDLL(name)
        trim = getattr(_libc, "malloc_trim", None)
        if trim is not None:
            trim(0)
    except OSError as exc:  # not glibc, or no libc to load: nothing to release
        logger.debug("malloc_trim unavailable: %s", exc)
