"""Search within one episode for what a listener remembers (operator 2026-10-10).

The use case: a listener remembers a few words from an episode and wants that part again, to
highlight it or to find the insight about it. Two additions to the Brief's search, both reading
only the episode's timed transcript (its ``segments.json``) — no index, no model:

* :func:`exact_passages` — the passages that contain every remembered word, verbatim, with their
  real times. Measured on 94 real episodes, four
  remembered words verbatim found their passage in the search's top 10 only 73% of the time; a
  plain word search found it every time, usually as the only match.
* :func:`time_transcript_hits` — a real start time for the search's transcript results. The index
  held none (``timestamp_start_ms`` 0 on prod: the indexer read times only from
  ``summary.timestamps``, which the pipeline does not write), so "Play from" jumped to 0:00. The
  indexer now times chunks from the segments and migration 0028 times the rows already indexed;
  this still finds the result's words in the timed transcript, which narrows a passage-long chunk
  to the moment they were said, and covers an index not yet migrated.

With the corpus served from rows (``PODCAST_CORPUS_SERVED_FROM_ROWS``) every reader here takes the
segment entries from ``corpus.segments`` (``db.transcript_segments``: the served raw transcript,
the ad-free one as the fallback, as the files are tried) and maps them with the same
``to_contract_segments``; the caches key on the catalog token instead of a file's mtime.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from podcast_scraper import read_hooks
from podcast_scraper.db.settings import corpus_served_from_rows
from podcast_scraper.document_cut import seconds_to_ms
from podcast_scraper.server.content_source import transcript_corpus_relpath, transcript_relpath
from podcast_scraper.server.corpus_catalog import _load_metadata_doc, CatalogEpisodeRow
from podcast_scraper.server.schemas import TranscriptSegment
from podcast_scraper.server.segments_view import (
    _voice_key,
    KIND_UNIDENTIFIED,
    segments_relpaths_for_transcript,
    to_contract_segments,
)
from podcast_scraper.utils.path_validation import safe_relpath_under_corpus_root

logger = logging.getLogger(__name__)

Segment = Tuple[int, int, str]  # (start_ms, end_ms, text)

_WORD = re.compile(r"\w+(?:'\w+)?")
#: Words a remembered query drops when it has others: "the worst week" is about worst + week.
_STOP = frozenset(
    "a an and are as at be but by for from had has have he her his i if in is it its me my no not "
    "of on or our she so that the their them they this to too us was we were what when which who "
    "will with you your".split()
)
#: How many consecutive segments one exact passage may span. A remembered phrase can straddle a
#: segment boundary (Whisper cuts mid-sentence), and three keeps a passage to a sentence or two.
_MAX_SPAN = 3
#: Consecutive words matched when locating a result's text in the transcript.
_ANCHOR = 6


def _words(text: str) -> List[str]:
    return _WORD.findall(text.lower())


def _terms(query: str) -> List[str]:
    words = _words(query)
    content = [w for w in words if w not in _STOP]
    return content or words


def _form(word: str) -> str:
    """The same key for a word's inflections: plural, -ed, -ing (operator 2026-10-10).

    "invested" / "investing" / "invests" -> "invest"; "policies" -> "policy"; "making" / "make"
    -> "mak". Deliberately not a stemmer: one only strips inflections, so "police" and "policy"
    stay apart (the over-merge ``graph_id_utils`` avoids for the same reason).
    """
    w = word.lower()
    if len(w) <= 3:
        return w
    if w.endswith(("ies", "ied")) and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        base = w[:-2]
    elif w.endswith(("ches", "shes", "sses", "xes", "zes")):
        base = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        base = w[:-1]
    else:
        base = w
    if len(base) > 3 and base[-1] == base[-2] and base[-1] not in "lsz":
        base = base[:-1]  # the doubled consonant goes: running and stopped meet run and stop
    if len(base) > 3 and base.endswith("e"):
        base = base[:-1]  # make -> mak, so making and make meet
    return base


def _hit(
    segments: Sequence[Segment], i: int, j: int, episode_id: str, match: str
) -> Dict[str, Any]:
    start_ms, end_ms = segments[i][0], segments[j][1]
    return {
        "doc_id": f"exact:{episode_id}:{start_ms}",
        "score": 1.0,
        "text": " ".join(segments[k][2].strip() for k in range(i, j + 1)),
        "source_tier": "segment",
        "metadata": {
            "doc_type": "transcript",
            "match": match,
            "episode_id": episode_id,
            "timestamp_start_ms": start_ms,
            "timestamp_end_ms": end_ms,
        },
    }


def exact_passages(
    segments: Sequence[Segment], query: str, *, episode_id: str, limit: Optional[int] = 20
) -> List[Dict[str, Any]]:
    """Passages holding the remembered words verbatim (case-insensitive, whole words).

    First the words exactly as typed, in order (``phrase``) — found in the transcript's running
    words, so a phrase Whisper cut across two segments is found whole. Then passages with every
    content word in any order (``words``): the smallest run of up to ``_MAX_SPAN`` segments that
    holds them all. Then what memory changes (eval: a word in another form, or one word
    misremembered, was found by these exact tiers 1-5% of the time): every word in some form
    (``forms``: "invested" finds "investing"), and, for three or more words, all but one of them
    (``most``). Each group in episode order; a passage is listed once, and carries the transcript
    words it matched (``marks``) so the reader can see why. ``limit=None`` returns every passage
    (the Brief's word search, operator 2026-10-12: not limited).
    """
    typed = _words(query)
    terms = _terms(query)
    if not terms:
        return []
    words: List[str] = []
    word_seg: List[int] = []
    seg_words: List[List[str]] = []
    for k, (_, _, text) in enumerate(segments):
        ws = _words(text)
        seg_words.append(ws)
        words.extend(ws)
        word_seg.extend([k] * len(ws))

    found: List[Dict[str, Any]] = []
    taken: set[int] = set()
    n = len(typed)
    for p in range(len(words) - n + 1):
        if words[p : p + n] == typed and word_seg[p] not in taken:
            i, j = word_seg[p], word_seg[p + n - 1]
            found.append(_hit(segments, i, j, episode_id, "phrase"))
            taken.update(range(i, j + 1))

    for p_hit in found:
        p_hit["metadata"]["marks"] = sorted(set(typed))

    def spans(keys: List[set], wanted: set, need: int, match: str, key: Any) -> None:
        i = 0
        while i < len(segments):
            if i in taken or not wanted & keys[i]:
                i += 1
                continue
            for span in range(1, _MAX_SPAN + 1):
                j = i + span - 1
                if j >= len(segments) or j in taken:
                    break
                if len(wanted & set().union(*keys[i : j + 1])) >= need:
                    hit = _hit(segments, i, j, episode_id, match)
                    hit["metadata"]["marks"] = sorted(
                        {w for k in range(i, j + 1) for w in seg_words[k] if key(w) in wanted}
                    )
                    found.append(hit)
                    taken.update(range(i, j + 1))
                    i = j
                    break
            i += 1

    exact = set(terms)
    spans([set(ws) for ws in seg_words], exact, len(exact), "words", lambda w: w)
    forms = {_form(t) for t in terms}
    seg_forms = [{_form(w) for w in ws} for ws in seg_words]
    spans(seg_forms, forms, len(forms), "forms", _form)
    if len(forms) >= 3:
        spans(seg_forms, forms, len(forms) - 1, "most", _form)
    return found[:limit]


def word_matches(results: List[Any], query: str) -> List[Any]:
    """The results that hold every remembered word, in some form; the rest are dropped.

    The Brief's search is a word search (operator 2026-10-12): a result found only by meaning, with
    none of the typed words in it, read as a wrong answer ("Intervention" returned a welcome line).
    The index ranks by words and meaning together, so its results are kept only when their own text
    has each content word in some form (:func:`_form`: "interventions" for "intervention"), and they
    carry the words they matched (``marks``) like the verbatim passages do. In place on each kept
    hit's metadata; the order is the index's.
    """
    forms = {_form(t) for t in _terms(query)}
    if not forms:
        return []
    kept: List[Any] = []
    for hit in results:
        ws = _words(hit.text or "")
        if not forms <= {_form(w) for w in ws}:
            continue
        md = dict(hit.metadata) if isinstance(hit.metadata, dict) else {}
        md["marks"] = sorted({w for w in ws if _form(w) in forms})
        hit.metadata = md
        kept.append(hit)
    return kept


def _locate(
    hit_words: Sequence[str], index: Dict[Tuple[str, ...], int], from_end: bool
) -> Optional[int]:
    """Transcript word position where the result's text is first (or last) found.

    The first run of ``_ANCHOR`` words that occurs in the transcript, from the start (or the end).
    Its own position, not projected back by the words before it: those can be a speaker label the
    timed segments do not carry ("Nora:"), and projecting over it lands in the segment before.
    """
    n = len(hit_words)
    if n < _ANCHOR:
        return None
    offsets = range(n - _ANCHOR, -1, -1) if from_end else range(0, n - _ANCHOR + 1)
    for off in offsets:
        pos = index.get(tuple(hit_words[off : off + _ANCHOR]))
        if pos is not None:
            return pos + _ANCHOR - 1 if from_end else pos
    return None


def time_transcript_hits(results: List[Any], segments: Sequence[Segment]) -> None:
    """Give each transcript result its real start and end time, found by its words.

    In place, on the response's hit models. A result whose words cannot be found keeps no time
    (both ``None``), so the app shows no "Play from" rather than one that jumps to 0:00.
    """
    word_seg: List[int] = []
    words: List[str] = []
    for k, (_, _, text) in enumerate(segments):
        ws = _words(text)
        words.extend(ws)
        word_seg.extend([k] * len(ws))
    index: Dict[Tuple[str, ...], int] = {}
    for p in range(len(words) - _ANCHOR + 1):
        index.setdefault(tuple(words[p : p + _ANCHOR]), p)
    for hit in results:
        md = hit.metadata if isinstance(hit.metadata, dict) else {}
        if md.get("doc_type") != "transcript" or md.get("match"):
            continue
        hit_words = _words(hit.text or "")
        first = _locate(hit_words, index, from_end=False)
        last = _locate(hit_words, index, from_end=True)
        timed = dict(md)
        if first is None or not words:
            timed["timestamp_start_ms"] = None
            timed["timestamp_end_ms"] = None
        else:
            first = min(max(first, 0), len(words) - 1)
            timed["timestamp_start_ms"] = segments[word_seg[first]][0]
            if last is not None:
                last = min(max(last, first), len(words) - 1)
                timed["timestamp_end_ms"] = segments[word_seg[last]][1]
        hit.metadata = timed


def episode_segments_relpath(root: Path, row: CatalogEpisodeRow) -> Optional[str]:
    """The corpus-relative path of the file :func:`episode_segments` reads, or None."""
    if _from_rows(row):
        # No segments file: rows keep the segments (``_rows_timeline``).
        return None
    doc = _load_metadata_doc(root / row.metadata_relative_path)
    content = doc.get("content") if isinstance(doc, dict) else None
    transcript_rel = transcript_relpath(content if isinstance(content, dict) else {})
    if transcript_rel is None:
        return None
    corpus_rel = transcript_corpus_relpath(row.metadata_relative_path, transcript_rel)
    for candidate in segments_relpaths_for_transcript(corpus_rel):
        safe = safe_relpath_under_corpus_root(root, candidate)
        if safe and (root / safe).is_file():
            return str(safe)
    return None


def _from_rows(row: CatalogEpisodeRow) -> bool:
    return corpus_served_from_rows() and row.item_id is not None


class _RowsTimeline(NamedTuple):
    """An episode's transcript entries from rows (``db.transcript_segments``), read on one
    connection: those of the transcript the files try first, else the ad-free one's
    (``adfree_only``), and the ad-free entries, read once."""

    entries: Optional[List[Dict[str, Any]]]
    adfree_only: bool
    adfree: Optional[List[Dict[str, Any]]]


def _rows_timeline(row: CatalogEpisodeRow) -> _RowsTimeline:
    """The timeline a listener reads: the variant ``intents.served_variant`` names for
    ``READING`` (the English render of a translated item, else its ``raw`` body, else only the
    ad-free one), and the ad-free entries."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    assert row.item_id is not None
    with read_connection(corpus_ro_engine()) as conn:
        return _rows_timeline_on(conn, row.item_id)


def _rows_timeline_on(conn: Any, item_id: int) -> _RowsTimeline:
    """:func:`_rows_timeline` of the item ``item_id`` on ``conn``."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.transcript_segments import raw_segments

    adfree = raw_segments(conn, item_id, "adfree")
    variant = intents.served_variant(conn, item_id, intents.READING)
    if variant is not None and variant != "adfree":
        entries = raw_segments(conn, item_id, variant)
        if entries is not None:
            return _RowsTimeline(entries, False, adfree)
    return _RowsTimeline(adfree, True, adfree)


def _rows_timelines(item_ids: Sequence[int]) -> Dict[int, _RowsTimeline]:
    """:func:`_rows_timeline` of many items in two statements, the served variants of their
    transcripts and the segments of the documents read (R2 of database's review, 2026-12-03: a cold
    reel-topics call read five statements an episode)."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.importers.corpus_documents import variant_for
    from podcast_scraper.db.transcript_segments import raw_segments_of_documents

    keys = sorted(set(item_ids))
    if not keys:
        return {}
    with read_connection(corpus_ro_engine()) as conn:
        served = intents.served_variants_of(conn, keys)
        picked: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
        wanted: Dict[int, int] = {}
        for item_id in keys:
            language, variants = served.get(item_id, (None, {}))
            adfree_doc = variants.get("adfree")
            variant = variant_for(intents.READING, variants, language)
            reading_doc = variants[variant] if variant is not None and variant != "adfree" else None
            picked[item_id] = (adfree_doc, reading_doc)
            wanted.update({doc: item_id for doc in (adfree_doc, reading_doc) if doc is not None})
        entries_of = raw_segments_of_documents(conn, wanted)
    out: Dict[int, _RowsTimeline] = {}
    for item_id, (adfree_doc, reading_doc) in picked.items():
        adfree = entries_of[adfree_doc] if adfree_doc is not None else None
        entries = entries_of[reading_doc] if reading_doc is not None else None
        out[item_id] = (
            _RowsTimeline(entries, False, adfree)
            if entries is not None
            else _RowsTimeline(adfree, True, adfree)
        )
    return out


def _rows_cached(root: Path, namespace: str, row: CatalogEpisodeRow, build: Any) -> Any:
    from podcast_scraper import perf_cache

    return perf_cache.get_or_compute(
        namespace, f"item:{row.item_id}", perf_cache.corpus_mtime(root), build
    )


def episode_segments(root: Path, row: CatalogEpisodeRow) -> Optional[List[Segment]]:
    """The episode's canonical timed transcript as ``(start_ms, end_ms, text)``, or None.

    The same candidates, in the same order, as ``GET /segments`` serves by default: the raw
    canonical file first (its timestamps run on the original audio the player streams), the
    ad-free one only as a fallback.
    """
    if _from_rows(row):
        entries = _rows_timeline(row).entries
        return None if entries is None else _segments_of(entries)
    safe = episode_segments_relpath(root, row)
    if safe is None:
        return None
    raw = _read_segments_json(root / safe)
    return None if raw is None else _segments_of(raw)


def _read_segments_json(path: Path) -> Any:
    """The parsed segments file, or None (logged) when it cannot be read."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Unreadable segments file %s: %s", path, exc)
        return None


def _ms(seconds: Any) -> int:
    """Seconds as milliseconds, rounded half up as the segment rows store them
    (``document_cut.seconds_to_ms``): truncating turned a stored 1948 ms, read back as 1.948 s,
    into 1947."""
    return seconds_to_ms(seconds) or 0


def _segments_of(raw: Any) -> List[Segment]:
    """``(start_ms, end_ms, text)`` of each entry ``to_contract_segments`` keeps, in its order
    (by start, stable), read straight from the entries: a contract segment, its speaker label and
    its id per entry were 2.2 s of a cold search's hit timing (py-spy, 2026-12-25). A negative time
    goes the contract's way, which refuses it."""
    if not isinstance(raw, list):
        return []
    rows: List[Tuple[float, float, str]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        try:
            start, end = float(entry["start"]), float(entry["end"])
        except (KeyError, TypeError, ValueError):
            continue
        text = entry.get("text")
        if not (math.isfinite(start) and math.isfinite(end)) or not isinstance(text, str):
            continue
        if start < 0 or end < 0:
            return _segments_from(to_contract_segments(raw))
        rows.append((start, end, text))
    rows.sort(key=lambda r: r[0])
    return [(_ms(start), _ms(end), text) for start, end, text in rows]


def _segments_from(contract: List[TranscriptSegment]) -> List[Segment]:
    return [(_ms(s.start), _ms(s.end), s.text) for s in contract]


def _segment_dicts_of(raw: Any) -> List[Dict[str, Any]]:
    segs = raw.get("segments", raw) if isinstance(raw, dict) else raw
    return [s for s in segs if isinstance(s, dict)] if isinstance(segs, list) else []


def _segment_dicts(path: Path) -> List[Dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return _segment_dicts_of(raw)


def _merge_spans(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        elif hi > lo:
            out.append((lo, hi))
    return out


def ad_spans_from_segments(
    raw: List[Dict[str, Any]], adfree: Optional[List[Dict[str, Any]]]
) -> List[Tuple[int, int]]:
    """Ad stretches of the raw timeline as ``(start_ms, end_ms)``, merged and sorted.

    From what is already on disk, in this order of evidence: with the ad-free segments the
    pipeline wrote, the raw segments it left out (the ad-free file keeps raw start times, so a
    missing start is a cut) — the very cut every insight was extracted after. Without that file
    (or with an empty one), the ad reads the same detector finds
    (:func:`podcast_scraper.read_hooks.ad_reads`).
    Either way, any segment diarization voiced as ``commercial``.
    """
    spans: List[Tuple[int, int]] = []
    if adfree:
        kept = {round(float(s.get("start") or 0.0), 2) for s in adfree}
        spans += [
            (_ms(s.get("start") or 0.0), _ms(s.get("end") or 0.0))
            for s in raw
            if round(float(s.get("start") or 0.0), 2) not in kept
        ]
    else:
        spans += read_hooks.ad_reads(raw)
    spans += [
        (_ms(s.get("start") or 0.0), _ms(s.get("end") or 0.0))
        for s in raw
        if s.get("voice_type") == "commercial"
    ]
    return _merge_spans(spans)


def item_ad_spans(conn: Any, item_id: int) -> List[Tuple[int, int]]:
    """:func:`episode_ad_spans` from rows for the item ``item_id`` on ``conn``, uncached: what
    audio sync's reference build reads (``reference.build``) with no catalog row to hand."""
    read = _rows_timeline_on(conn, item_id)
    if read.entries is None or read.adfree_only:
        return []
    return ad_spans_from_segments(read.entries, read.adfree)


def episode_ad_spans(root: Path, row: CatalogEpisodeRow) -> List[Tuple[int, int]]:
    """:func:`ad_spans_from_segments` for an episode's raw canonical segments, cached until the
    file changes. ``[]`` when the episode has no raw segments (an ad-free file alone has no ads to
    find, and its timeline is the one the clips would then use)."""
    from podcast_scraper import perf_cache

    if _from_rows(row):
        from podcast_scraper.db.engines import corpus_ro_engine, read_connection

        def from_rows() -> List[Tuple[int, int]]:
            assert row.item_id is not None
            with read_connection(corpus_ro_engine()) as conn:
                return item_ad_spans(conn, row.item_id)

        rows_spans: List[Tuple[int, int]] = _rows_cached(
            root, "app_episode_ad_spans", row, from_rows
        )
        return rows_spans
    safe = episode_segments_relpath(root, row)
    if safe is None or safe.endswith(".adfree.segments.json"):
        return []
    path = root / safe
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return []

    spans: List[Tuple[int, int]] = perf_cache.get_or_compute(
        "app_episode_ad_spans", str(path), mtime, lambda: _ad_spans_at(path, _segment_dicts(path))
    )
    return spans


def _ad_spans_at(path: Path, raw_dicts: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """:func:`ad_spans_from_segments` for the raw segments of ``path``, with its ad-free file."""
    adfree_path = path.with_name(path.name[: -len(".segments.json")] + ".adfree.segments.json")
    adfree = _segment_dicts(adfree_path) if adfree_path.is_file() else None
    return ad_spans_from_segments(raw_dicts, adfree)


def episode_turn_starts(root: Path, row: CatalogEpisodeRow) -> frozenset[int]:
    """Start (ms) of every segment whose speaker differs from the one before it: where one person
    stops and another starts. Unknown speakers are never a change. Cached until the file changes.

    A short listen is a clip of the person making the point, so it ends where they do — the next
    voice was a host's sponsor credit or native ad as often as a question (2026-10-12)."""
    from podcast_scraper import perf_cache

    if _from_rows(row):

        def from_rows() -> frozenset[int]:
            entries = _rows_timeline(row).entries
            return frozenset() if entries is None else _turn_starts_of(entries)

        rows_turns: frozenset[int] = _rows_cached(root, "app_episode_turn_starts", row, from_rows)
        return rows_turns
    safe = episode_segments_relpath(root, row)
    if safe is None:
        return frozenset()
    path = root / safe
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return frozenset()

    def build() -> frozenset[int]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return frozenset()
        return _turn_starts_of(raw)

    turns: frozenset[int] = perf_cache.get_or_compute(
        "app_episode_turn_starts", str(path), mtime, build
    )
    return turns


def _turn_starts_of(raw: Any) -> frozenset[int]:
    return _turn_starts_from(to_contract_segments(raw))


def _turn_starts_from(contract: List[TranscriptSegment]) -> frozenset[int]:
    starts: set[int] = set()
    prev: Optional[str] = None
    for seg in contract:
        if seg.speaker and prev and seg.speaker != prev:
            starts.add(_ms(seg.start))
        if seg.speaker:
            prev = seg.speaker
    return frozenset(starts)


def _kept_start(entry: Any) -> Optional[float]:
    """An entry's start in seconds when :func:`_timeline_of_entries` keeps it, else ``None``."""
    if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
        return None
    try:
        start, end = float(entry["start"]), float(entry["end"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(start) and math.isfinite(end)):
        return None
    if start < 0 or end < 0:
        raise ValueError("a segment time is negative")
    return start


def _voice(entry: Any) -> Optional[Tuple[str, str]]:
    """Who a kept entry shows as, for comparing turns. An unidentified voice is compared by the
    voice that numbers it, so a window needs no episode-wide numbering."""
    kind, speaker = read_hooks.segment_speaker(entry)
    if kind == KIND_UNIDENTIFIED:
        return KIND_UNIDENTIFIED, _voice_key(entry)
    return ("", speaker) if speaker else None


def voiced(entry: Any) -> bool:
    """Whether a turn can start or end at ``entry``: the windowed read passes the last voiced
    entry before its window to :func:`turn_starts_in_window`."""
    return _kept_start(entry) is not None and _voice(entry) is not None


def turn_starts_in_window(entries: Sequence[Any], speaker_before: Optional[Any]) -> frozenset[int]:
    """The turn starts :func:`_timeline_of_entries` finds among ``entries``, a clip window's
    segments (every entry starting in one range), given ``speaker_before``, the last
    :func:`voiced` entry before the window (``None``, or an entry that is not voiced, when there
    is none). For every start inside the window it is what the whole list gives (batch 5 row 4: a
    clip reads its window, not the transcript).

    The whole list orders entries with equal starts as the transcript does, and the next turn can
    depend on which voice comes last. So when every entry carries an int ``position`` (rows'
    entries do) they may come in any order; otherwise they must come in transcript order.

    Raises ``ValueError`` on a negative time among ``entries``; the whole list refuses one
    anywhere in the transcript, so whether to check outside the window is the windowed read's to
    decide.

    Not covered: a named speaker shown with exactly an unidentified voice's label ("Unidentified
    speaker 2"); the whole list compares those as text, this as different voices."""
    prev = _voice(speaker_before) if voiced(speaker_before) else None
    kept = [(start, entry) for entry in entries if (start := _kept_start(entry)) is not None]
    positioned = all(type(entry.get("position")) is int for _s, entry in kept)
    order = [
        (start, entry["position"] if positioned else index, entry)
        for index, (start, entry) in enumerate(kept)
    ]
    order.sort(key=lambda row: (row[0], row[1]))
    starts: set[int] = set()
    for start, _at, entry in order:
        voice = _voice(entry)
        if voice is not None and prev is not None and voice != prev:
            starts.add(_ms(start))
        if voice is not None:
            prev = voice
    return frozenset(starts)


def episode_timeline(
    root: Path, row: CatalogEpisodeRow
) -> Tuple[Optional[List[Segment]], List[Tuple[int, int]], frozenset[int]]:
    """:func:`episode_segments`, :func:`episode_ad_spans` and :func:`episode_turn_starts` from ONE
    read of the metadata and the segments file, uncached: for scoring every episode's reel clips,
    where each of the three read both files again (2026-10-16: 3 parses of each per episode,
    ~30% of the scoring time). The segments are converted to the contract once, for both the
    segments and the turns (R2 of database's review: 4.2 s of a cold reel-topics call)."""
    if _from_rows(row):
        return _timeline_of_rows(_rows_timeline(row))
    safe = episode_segments_relpath(root, row)
    if safe is None:
        return None, [], frozenset()
    path = root / safe
    raw = _read_segments_json(path)
    if raw is None:
        return None, [], frozenset()
    ads = (
        [] if safe.endswith(".adfree.segments.json") else _ad_spans_at(path, _segment_dicts_of(raw))
    )
    segments, turns = _timeline_of_entries(raw)
    return segments, ads, turns


Timeline = Tuple[Optional[List[Segment]], List[Tuple[int, int]], frozenset[int]]


def _timeline_of_rows(read: _RowsTimeline) -> Timeline:
    if read.entries is None:
        return None, [], frozenset()
    rows_ads = [] if read.adfree_only else ad_spans_from_segments(read.entries, read.adfree)
    segments, turns = _timeline_of_entries(read.entries)
    return segments, rows_ads, turns


def _timeline_of_entries(raw: Any) -> Tuple[List[Segment], frozenset[int]]:
    """:func:`_segments_from` and :func:`_turn_starts_from` of ``to_contract_segments(raw)``, in
    one pass over the entries: a pydantic segment per entry, then a pass each for the segments and
    the turns, were 0.7 s of a cold reel-topics build (py-spy, 2026-12-25). The speaker hook is
    called per entry as the contract calls it, and unidentified voices are numbered as it numbers
    them. A negative time goes the contract's way, which refuses it."""
    if not isinstance(raw, list):
        return [], frozenset()
    rows: List[Tuple[float, float, str, Optional[str], Optional[str], Dict[str, Any]]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        try:
            start, end = float(entry["start"]), float(entry["end"])
        except (KeyError, TypeError, ValueError):
            continue
        text = entry.get("text")
        if not (math.isfinite(start) and math.isfinite(end)) or not isinstance(text, str):
            continue
        if start < 0 or end < 0:
            contract = to_contract_segments(raw)
            return _segments_from(contract), _turn_starts_from(contract)
        kind, speaker = read_hooks.segment_speaker(entry)
        rows.append((start, end, text, kind, speaker, entry))
    rows.sort(key=lambda r: r[0])
    numbers: Dict[str, int] = {}
    label: Optional[str] = None
    segments: List[Segment] = []
    starts: set[int] = set()
    prev: Optional[str] = None
    for start, end, text, kind, speaker, entry in rows:
        start_ms = _ms(start)
        if kind == KIND_UNIDENTIFIED:
            index = numbers.setdefault(_voice_key(entry), len(numbers) + 1)
            if label is None:
                label = read_hooks.unidentified_label()
            speaker = f"{label} {index}"
        segments.append((start_ms, _ms(end), text))
        if speaker and prev and speaker != prev:
            starts.add(start_ms)
        if speaker:
            prev = speaker
    return segments, frozenset(starts)


def episode_timelines(root: Path, rows: Sequence[CatalogEpisodeRow]) -> List[Timeline]:
    """:func:`episode_timeline` of each row, in order: the rows-served ones read in two statements
    for all of them, the others as :func:`episode_timeline` reads them."""
    batch = _rows_timelines([row.item_id for row in rows if _from_rows(row) and row.item_id])
    return [
        (
            _timeline_of_rows(batch[row.item_id])
            if _from_rows(row) and row.item_id in batch
            else episode_timeline(root, row)
        )
        for row in rows
    ]


#: Milliseconds either side of a raw window that its ad-free twins are read over: the ad-free cut
#: matches a raw start to two decimals of a second (:func:`ad_spans_from_segments`).
_TWIN_MARGIN_MS = 10


def window_timelines(
    items: Sequence[Tuple[int, Sequence[Tuple[int, int]]]],
    reasons: Optional[Dict[int, str]] = None,
) -> Dict[int, Optional[Timeline]]:
    """For each ``(item_id, windows)`` (``app_moments.clip_windows``), served from rows, a timeline
    that gives every clip in those windows what :func:`episode_timelines` gives it: the segments
    that overlap them, the ad spans over them and the turn starts inside them, read from those
    windows alone (batch 5 row 4: a reel read every linked episode's whole transcript).

    ``None`` for an item that needs its whole read:

    - its raw transcript is served with no ad-free one, or an empty one: its ads then come from
      ``read_hooks.ad_reads`` over the whole transcript;
    - none of the :data:`WINDOW_LOOKBACK` entries before a window is voiced, so the last voiced
      entry before it is unread;
    - a window's starts run backwards in ``seq`` order, where "before the window" in the
      transcript's order is not the rows before it;
    - a time is negative. The whole list refuses one anywhere in the transcript, a window only one
      inside it, so the item is read whole rather than judged on its windows.

    ``reasons``, when given, gets each ``None`` item's reason: ``no_adfree``, ``unvoiced_before``,
    ``out_of_order`` (a negative time included).
    """
    why: Dict[int, str] = {} if reasons is None else reasons
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.importers.corpus_documents import variant_for
    from podcast_scraper.db.transcript_segments import (
        documents_with_entries,
        entries_in_windows,
        Window,
        WINDOW_LOOKBACK,
    )

    asked = {int(i): list(w) for i, w in items if w}
    if not asked:
        return {}
    keys = sorted(asked)
    out: Dict[int, Optional[Timeline]] = {}
    with read_connection(corpus_ro_engine()) as conn:
        served = intents.served_variants_of(conn, keys)
        docs: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
        for item_id in keys:
            language, variants = served.get(item_id, (None, {}))
            variant = variant_for(intents.READING, variants, language)
            reading = variants[variant] if variant is not None and variant != "adfree" else None
            docs[item_id] = (reading, variants.get("adfree"))
        has = documents_with_entries(
            conn, {d: i for i, pair in docs.items() for d in pair if d is not None}
        )
        plan: Dict[int, Tuple[int, bool]] = {}
        for item_id, (reading, adfree) in docs.items():
            reading = reading if reading in has else None
            adfree = adfree if adfree in has else None
            if reading is None and adfree is None:
                out[item_id] = (None, [], frozenset())
            elif reading is not None and adfree is None:
                out[item_id] = None
                why[item_id] = "no_adfree"
            else:
                plan[item_id] = (reading or adfree, reading is None)  # type: ignore[assignment]
        raw_windows = [
            Window(item_id, doc, lo, hi)
            for item_id, (doc, _only) in plan.items()
            for lo, hi in asked[item_id]
        ]
        raw = entries_in_windows(conn, raw_windows, before=True)
        by_item: Dict[int, List[Tuple[Window, Any]]] = {}
        for window, read in zip(raw_windows, raw):
            by_item.setdefault(window.item_id, []).append((window, read))
        twins: List[Window] = []
        for item_id, reads in by_item.items():
            if plan[item_id][1]:
                continue
            adfree_doc = docs[item_id][1]
            assert adfree_doc is not None
            for window, read in reads:
                starts = [_ms(e["start"]) for e in read.entries] or [window.lo]
                twins.append(
                    Window(
                        item_id,
                        adfree_doc,
                        max(0, min(starts) - _TWIN_MARGIN_MS),
                        window.hi + _TWIN_MARGIN_MS,
                    )
                )
        twin_reads = entries_in_windows(conn, twins, by_start=True)
    adfree_of: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for window, read in zip(twins, twin_reads):
        if not _in_order(read.entries):
            out[window.item_id] = None
            why[window.item_id] = "out_of_order"
        adfree_of.setdefault(window.item_id, {}).update(zip(read.seqs, read.entries))
    for item_id, reads in by_item.items():
        if item_id in out:
            continue
        timeline, reason = _window_timeline(
            reads, plan[item_id][1], adfree_of.get(item_id, {}), WINDOW_LOOKBACK
        )
        out[item_id] = timeline
        if reason:
            why[item_id] = reason
    return out


def _in_order(entries: Sequence[Dict[str, Any]]) -> bool:
    """The entries' starts never run backwards, and no time is negative."""
    starts = [float(e["start"]) for e in entries]
    if any(t < 0 for e in entries for t in (float(e["start"]), float(e["end"]))):
        return False
    return all(a <= b for a, b in zip(starts, starts[1:]))


def _window_timeline(
    reads: Sequence[Tuple[Any, Any]],
    adfree_only: bool,
    adfree: Mapping[int, Dict[str, Any]],
    lookback: int,
) -> Tuple[Optional[Timeline], Optional[str]]:
    """One item's timeline from its windows' reads, or ``None`` and why when it needs its whole
    read (:func:`window_timelines`)."""
    union: Dict[int, Dict[str, Any]] = {}
    turns: set[int] = set()
    for window, read in reads:
        if not _in_order([*read.before, *read.entries]):
            return None, "out_of_order"
        before = next((e for e in reversed(read.before) if voiced(e)), None)
        if before is None and len(read.before) >= lookback:
            return None, "unvoiced_before"
        inside = turn_starts_in_window(read.entries, before)
        turns.update(t for t in inside if window.lo <= t <= window.hi)
        union.update(zip(read.seqs, read.entries))
    entries = [union[seq] for seq in sorted(union)]
    segments = _segments_of(entries)
    if adfree_only:
        return (segments, [], frozenset(turns)), None
    twins = [adfree[seq] for seq in sorted(adfree)]
    return (segments, ad_spans_from_segments(entries, twins), frozenset(turns)), None


def time_hits_by_episode(root: Path, results: List[Any], rows: Iterable[CatalogEpisodeRow]) -> None:
    """:func:`time_transcript_hits` for results from many episodes (global search, Mine).

    One timed-transcript read per episode that has a transcript result, at most one per result.
    Episodes are matched by ``episode_id`` (and ``feed_id`` when the hit carries it).
    """
    by_scope: Dict[Tuple[str, str], CatalogEpisodeRow] = {}
    by_episode: Dict[str, CatalogEpisodeRow] = {}
    for row in rows:
        if row.episode_id:
            by_scope[(row.feed_id or "", row.episode_id)] = row
            by_episode.setdefault(row.episode_id, row)
    grouped: Dict[str, List[Any]] = {}
    for hit in results:
        md = hit.metadata if isinstance(hit.metadata, dict) else {}
        eid = md.get("episode_id")
        if md.get("doc_type") == "transcript" and not md.get("match") and isinstance(eid, str):
            grouped.setdefault(f"{md.get('feed_id') or ''}\x00{eid}", []).append(hit)
    for key, hits in grouped.items():
        feed, eid = key.split("\x00", 1)
        found = by_scope.get((feed, eid)) or by_episode.get(eid)
        segments = episode_segments(root, found) if found is not None else None
        if segments:
            time_transcript_hits(hits, segments)
        else:
            # No timed transcript to find it in: drop the false 0:00 rather than keep it.
            for hit in hits:
                hit.metadata = {
                    **hit.metadata,
                    "timestamp_start_ms": None,
                    "timestamp_end_ms": None,
                }
