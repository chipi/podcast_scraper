"""Which local audio belongs to which run of an episode, and which run is the latest (item 76).

An episode (a guid) is processed again and again; each run dir (``feeds/<feed>/run_*/``) holds that
run's ``metadata/<stem>.metadata.json`` and the ``media/`` file the run downloaded. The archive key
is ``sha256(guid)``, so every run's download maps to the same cold key, and which run's bytes cold
holds is decided by whichever uploaded first. The run that produced the episode's current
transcript is the LATEST run, and its audio is the one that belongs under the key.

The latest run is the one whose dir name holds the greatest timestamp token (the format
``utils.filesystem.TIMESTAMP_FORMAT`` writes, wherever it sits in the name: a run id, a uuid on
prod, may come before it). Lexical order of the whole name is not used, it orders by run id. It is
checked against each metadata record's ``processing.processing_timestamp``. When a run has no
token, two runs share the greatest, the processing timestamps order two runs against their tokens,
or the latest run names two different files, the guid's order is ambiguous and nothing is chosen
for it: no caller takes a file for an ambiguous guid. A guid with one run is not ambiguous.

A latest run that names no file of its own may have reused another run's transcript: a
re-derive records the transcript it read (``content.transcript_file_path``,
``../run_<old>/transcripts/x.txt``, an absolute path before 2026-10-03) and downloads nothing.
The audio that made that transcript is the file of the run holding it, taken only when that file
is named after the same episode (a media file is ``media/<transcript stem>.<ext>``,
``corpus_media.audio_relpath_for_transcript``): prod had a middle run's surviving file carrying
another episode's title (batch 5 row 40).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..utils.filesystem import TIMESTAMP_FORMAT
from .offload import (
    _find_run_dirs,
    _metadata_dir,
    _METADATA_SUFFIX,
    _safe_media_path,
    names_its_own_episode,
)

logger = logging.getLogger(__name__)


@dataclass
class RunRecord:
    """One run's metadata record of an episode: the run, its stamp, and the media file it names
    (``path`` is the resolved file when it exists, else None)."""

    run_dir: str
    stamp: Optional[datetime]
    path: Optional[Path]
    payload: Any = None  # what the caller keeps per record (the episode dict of the CLI)
    #: The transcript the record names, resolved against its run dir (it need not exist).
    transcript: Optional[Path] = None

    @property
    def run_name(self) -> str:
        return os.path.basename(self.run_dir)


@dataclass
class GuidRuns:
    """Every run record of one guid, the unreferenced media files of its runs, and the verdict."""

    guid: str
    records: List[RunRecord] = field(default_factory=list)
    orphans: List[Path] = field(default_factory=list)
    latest: Optional[RunRecord] = None
    ambiguous: str = ""
    #: The record whose file the latest run's audio is, when the latest run names none of its own
    #: and reused that record's run's transcript (this module's docstring).
    transcript_owner: Optional[RunRecord] = None
    #: Files a record of this guid names that are another episode's media
    #: (``offload.names_its_own_episode``): never this guid's file, never compared with its cold.
    mispaired: List[Path] = field(default_factory=list)

    def latest_file(self) -> Optional[Path]:
        """The file the latest run names, when the order is unambiguous and the file exists; or,
        when it names none, the file of the run whose transcript it reused."""
        if self.ambiguous or self.latest is None:
            return None
        if self.latest.path is None and self.transcript_owner is not None:
            return self.transcript_owner.path
        return self.latest.path

    def other_files(self) -> List[Path]:
        """Local files of this guid that are not the latest run's file: older runs' referenced
        files, and unreferenced ``media/`` files of any run."""
        latest = self.latest_file()
        seen = {str(latest)} if latest else set()
        out: List[Path] = []
        for path in [r.path for r in self.records if r.path is not None] + self.orphans:
            if str(path) not in seen:
                seen.add(str(path))
                out.append(path)
        return sorted(out)


def _parse_stamp(value: Any) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def run_time(run_name: str) -> Optional[datetime]:
    """The time token of a run dir name, or None when it has none or more than one.

    ``run_<timestamp>[_<hash>]`` and ``run_<run_id>_<timestamp>[_<hash>]`` both hold one
    ``TIMESTAMP_FORMAT`` token between underscores; a uuid run id, a config hash and a counter
    suffix do not parse as one, and an ``append`` dir has none."""
    found = []
    for part in run_name.split("_"):
        try:
            found.append(datetime.strptime(part, TIMESTAMP_FORMAT))
        except ValueError:
            continue
    return found[0] if len(found) == 1 else None


def _decide(item: GuidRuns) -> None:
    """Set ``latest`` (or ``ambiguous``) from the records: the run whose name holds the greatest
    timestamp token. A guid with several runs is ambiguous when a run has no token, two runs share
    the greatest one, or the processing timestamps order two runs against their tokens."""
    by_run: Dict[str, List[RunRecord]] = {}
    for rec in item.records:
        by_run.setdefault(rec.run_dir, []).append(rec)
    if len(by_run) == 1:
        top_dir = next(iter(by_run))
    else:
        tokens: Dict[str, datetime] = {}
        for run_dir in by_run:
            token = run_time(os.path.basename(run_dir))
            if token is None:
                item.ambiguous = f"run {os.path.basename(run_dir)} has no timestamp in its name"
                return
            tokens[run_dir] = token
        newest_token = max(tokens.values())
        tops = [d for d, t in tokens.items() if t == newest_token]
        if len(tops) > 1:
            item.ambiguous = "two runs have the same timestamp in their names, the greatest"
            return
        top_dir = tops[0]
        stamps: Dict[str, datetime] = {}
        for run_dir, recs in by_run.items():
            found = [r.stamp for r in recs if r.stamp is not None]
            if found:
                stamps[run_dir] = max(found)
        for a, sa in stamps.items():
            for b, sb in stamps.items():
                if tokens[a] < tokens[b] and sa >= sb:
                    item.ambiguous = "run names and processing timestamps disagree on the order"
                    return
    top_name = os.path.basename(top_dir)
    files = {str(r.path) for r in by_run[top_dir] if r.path is not None}
    if len(files) > 1:
        item.ambiguous = f"the latest run {top_name} names {len(files)} different files"
        return
    item.latest = next((r for r in by_run[top_dir] if r.path is not None), by_run[top_dir][0])
    if item.latest.path is None:
        item.transcript_owner = _transcript_owner(item.latest, by_run, top_dir)


def _transcript_path(run_dir: str, value: Any) -> Optional[Path]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return Path(os.path.realpath(Path(run_dir) / text))
    except OSError:
        return None


def _transcript_owner(
    latest: RunRecord, by_run: Dict[str, List[RunRecord]], top_dir: str
) -> Optional[RunRecord]:
    """The record of another run of the guid that holds the transcript ``latest`` names and a file
    named after it (this module's docstring), or None: none does, or two files would."""
    if latest.transcript is None:
        return None
    transcript = str(latest.transcript)
    stem = latest.transcript.stem
    found: Dict[str, RunRecord] = {}
    for run_dir, recs in by_run.items():
        if run_dir == top_dir or not transcript.startswith(os.path.realpath(run_dir) + os.sep):
            continue
        for rec in recs:
            if rec.path is not None and rec.path.stem == stem:
                found[str(rec.path)] = rec
    return next(iter(found.values())) if len(found) == 1 else None


def index_runs(corpus_dir: str) -> Dict[str, GuidRuns]:
    """``guid -> GuidRuns`` over every run dir of the corpus, read once."""
    from .offload import _episode_guid_by_idx_prefix, _media_root

    out: Dict[str, GuidRuns] = {}
    for run_dir in _find_run_dirs(corpus_dir):
        referenced = set()
        md = _metadata_dir(run_dir)
        for meta_path in sorted(md.glob(f"*{_METADATA_SUFFIX}")):
            try:
                doc: Any = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("archive runs: unreadable metadata %s: %s", meta_path, exc)
                continue
            if not isinstance(doc, dict):
                continue
            guid = str((doc.get("episode") or {}).get("guid") or "").strip()
            if not guid:
                continue
            relpath = str((doc.get("content") or {}).get("audio_relpath") or "").strip()
            media = _safe_media_path(run_dir, relpath) if relpath else None
            file = media if media is not None and media.is_file() else None
            if file is not None:
                referenced.add(str(file))
            stamp = _parse_stamp((doc.get("processing") or {}).get("processing_timestamp"))
            item = out.setdefault(guid, GuidRuns(guid))
            if file is not None and not names_its_own_episode(meta_path, file):
                item.mispaired.append(file)
                file = None  # still this guid's run, but not its file, nor anyone's orphan
            transcript = _transcript_path(
                run_dir, (doc.get("content") or {}).get("transcript_file_path")
            )
            item.records.append(RunRecord(run_dir, stamp, file, transcript=transcript))
        media_root = _media_root(run_dir)
        if not media_root.is_dir():
            continue
        for media_abs in sorted(p for p in media_root.iterdir() if p.is_file()):
            if str(media_abs.resolve()) in referenced:
                continue
            guid = _episode_guid_by_idx_prefix(run_dir, media_abs.name) or ""
            if guid:
                out.setdefault(guid, GuidRuns(guid)).orphans.append(media_abs.resolve())
    for item in out.values():
        if item.records:
            _decide(item)
        else:
            item.ambiguous = "no run names this episode's audio"
    return out


def latest_record(records: List[RunRecord]) -> Tuple[Optional[RunRecord], str]:
    """The record of the latest run among ``records`` (one guid's), by the rule of ``_decide``, or
    ``(None, reason)`` when the order cannot be told."""
    item = GuidRuns("", records=list(records))
    _decide(item)
    return (None, item.ambiguous) if item.ambiguous else (item.latest, "")
