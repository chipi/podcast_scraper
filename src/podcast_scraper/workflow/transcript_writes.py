"""The one way an episode's transcript file is written, so the corpus rows hear of it.

Under rows, ``db.corpus_writer.sync_rows`` replaces a stored item's transcript document only from
a transcript file its run wrote (``written``). A stage that rewrites ``<base>.txt``,
``<base>.cleaned.txt``, ``<base>.adfree.txt``, a ``<base>.<lang>.txt`` or a ``.segments.json`` /
``.admap.json`` beside them calls a function here instead of writing the file itself; the function
writes it exactly as that stage did and records the path in a process-local register keyed by the
transcripts directory. :func:`written_transcripts` hands the episode's recorded files to the sync
(``metadata_generation._sync_corpus_rows``), which clears them with :func:`forget` when it is done.
``tests/unit/podcast_scraper/workflow/test_transcript_writes_guard.py`` fails on any other write of
a transcript path under ``src/podcast_scraper``.

The API is the contract for code outside this package that writes transcripts (the ad cut, the
speaker relabel, the GI fallback): import it as ``podcast_scraper.workflow.transcript_writes``.

- :func:`write_transcript_bytes`, :func:`write_transcript_text`, :func:`write_transcript_json`:
  write a file, record it.
- :func:`replace_transcript` and :func:`restore_transcript`: ``os.replace``; the mark moves with
  the file. A staged file written here carries the run's mark onto the transcript path; a file this
  run did not write carries none, so a rollback that puts an older file back leaves its path
  unmarked and the sync keeps the rows (a migration's rows are newer than the files it left).
- :func:`discard`: drop a path from the register once its file is deleted, or once a rollback wrote
  older bytes back into it. The delete or the write stays the caller's.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from ..utils import filesystem

PathLike = Union[str, "os.PathLike[str]"]

_LOCK = threading.Lock()
#: Resolved transcripts directory -> the names of the files written in it that no sync has taken.
_REGISTER: Dict[str, Set[str]] = {}


def _split(path: PathLike) -> tuple[str, str]:
    resolved = Path(path).resolve()
    return str(resolved.parent), resolved.name


def _record(path: PathLike) -> None:
    directory, name = _split(path)
    with _LOCK:
        _REGISTER.setdefault(directory, set()).add(name)


def discard(path: PathLike) -> None:
    """Drop ``path`` from the register: its file was deleted, so a sync has nothing to take."""
    directory, name = _split(path)
    with _LOCK:
        names = _REGISTER.get(directory)
        if names is not None:
            names.discard(name)
            if not names:
                del _REGISTER[directory]


def write_transcript_bytes(path: PathLike, data: bytes, pipeline_metrics: Any = None) -> None:
    """``filesystem.write_file`` (parent directories made, I/O time logged and recorded on
    ``pipeline_metrics``), then record ``path``."""
    filesystem.write_file(str(path), data, pipeline_metrics=pipeline_metrics)
    _record(path)


def write_transcript_text(path: PathLike, text: str) -> None:
    """``Path.write_text(text, encoding="utf-8")``, then record ``path``."""
    Path(path).write_text(text, encoding="utf-8")
    _record(path)


def write_transcript_json(
    path: PathLike,
    payload: Any,
    *,
    indent: Optional[int] = None,
    ensure_ascii: bool = True,
    allow_nan: bool = True,
    atomic: bool = False,
) -> None:
    """Write ``payload`` as JSON, then record ``path``.

    The defaults are ``json``'s own; a site passes what it wrote before. ``atomic`` stages the file
    beside ``path`` and renames it into place (parent directories made), so a failure never leaves
    a half-written file at ``path``; without it the file is opened and written in place, as
    ``json.dump`` does."""
    kwargs: Dict[str, Any] = {
        "indent": indent,
        "ensure_ascii": ensure_ascii,
        "allow_nan": allow_nan,
    }
    if atomic:
        _atomic_bytes(path, json.dumps(payload, **kwargs).encode("utf-8"))
    else:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, **kwargs)
    _record(path)


def write_transcript_text_atomic(path: PathLike, text: str) -> None:
    """The text staged beside ``path`` and renamed into place (parent directories made), then
    record ``path``."""
    _atomic_bytes(path, text.encode("utf-8"))
    _record(path)


def _move_mark(src: PathLike, dst: PathLike) -> None:
    src_dir, src_name = _split(src)
    dst_dir, dst_name = _split(dst)
    with _LOCK:
        names = _REGISTER.get(src_dir)
        if names is not None and src_name in names:
            names.discard(src_name)
            if not names:
                del _REGISTER[src_dir]
            _REGISTER.setdefault(dst_dir, set()).add(dst_name)
            return
        dst_names = _REGISTER.get(dst_dir)
        if dst_names is not None:
            dst_names.discard(dst_name)
            if not dst_names:
                del _REGISTER[dst_dir]


def replace_transcript(src: PathLike, dst: PathLike) -> None:
    """``os.replace(src, dst)``; ``dst`` is marked exactly when ``src`` was."""
    os.replace(src, dst)
    _move_mark(src, dst)


def restore_transcript(src: PathLike, dst: PathLike) -> None:
    """``os.replace(src, dst)`` to undo a swap that failed part way. The mark moves with the file,
    as in :func:`replace_transcript`, so the path gets back the mark its file had."""
    os.replace(src, dst)
    _move_mark(src, dst)


def _atomic_bytes(path: PathLike, payload: bytes) -> None:
    directory = os.path.dirname(str(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _base_of(transcript_path: Path) -> str:
    """The episode's base name, as ``db.corpus_writer._base`` takes it."""
    return transcript_path.name.rsplit(".", 1)[0]


def _is_variant_of(name: str, base: str) -> bool:
    if not name.startswith(base):
        return False
    rest = name[len(base) :]
    return rest in _VARIANT_TAILS or _LANGUAGE_TAIL.fullmatch(rest) is not None


_VARIANT_TAILS = frozenset(
    {
        ".txt",
        ".cleaned.txt",
        ".adfree.txt",
        ".segments.json",
        ".adfree.segments.json",
        ".adfree.admap.json",
        ".admap.json",
    }
)
#: ``<base>.<lang>.txt`` and its segments, as ``corpus_documents._lang_files`` reads them.
_LANGUAGE_TAIL = re.compile(r"\.[a-z]{2,3}\.(?:txt|segments\.json)")


def is_transcript_name(name: str) -> bool:
    """Whether a file name could be one of an episode's transcript files, whatever its base: every
    variant ends in ``.txt``, ``.segments.json`` or ``.admap.json``. Broader than the variants (any
    ``.txt``), so a caller that refuses these refuses every transcript."""
    return name.endswith((".txt", ".segments.json", ".admap.json"))


def written_transcripts(transcript_path: Path) -> List[Path]:
    """The files of the episode ``transcript_path`` belongs to that were written through this
    module and not yet taken by a sync, as paths beside ``transcript_path`` (the form the sync
    compares)."""
    base = _base_of(transcript_path)
    directory = str(transcript_path.parent.resolve())
    with _LOCK:
        names = sorted(n for n in _REGISTER.get(directory, ()) if _is_variant_of(n, base))
    return [transcript_path.parent / name for name in names]


def forget(transcript_path: Path) -> None:
    """Clear the episode's recorded files, once a sync has taken them."""
    base = _base_of(transcript_path)
    directory = str(transcript_path.parent.resolve())
    with _LOCK:
        names = _REGISTER.get(directory)
        if names is None:
            return
        names.difference_update([n for n in names if _is_variant_of(n, base)])
        if not names:
            del _REGISTER[directory]
