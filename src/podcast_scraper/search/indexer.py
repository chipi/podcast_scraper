"""Embed-and-index corpus pipeline."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from filelock import FileLock, Timeout

from podcast_scraper import config, stage_hooks
from podcast_scraper.document_cut import ms_half_up, seconds_to_ms
from podcast_scraper.grounded_insights_view import gi_read_view
from podcast_scraper.kg.as_v3 import kg_as_v3
from podcast_scraper.providers.ml.model_registry import ModelRegistry
from podcast_scraper.search.chunker import chunk_transcript
from podcast_scraper.search.corpus_scope import (
    normalize_feed_id,
    vector_doc_scope_tag,
)
from podcast_scraper.summarization.summary_prose import prose_summary
from podcast_scraper.workflow.metadata_generation import _determine_gi_path, _determine_kg_path
from podcast_scraper.workflow.transcript_resolution import (
    load_transcript,
    resolve_text_path,
    TranscriptPurpose,
)

from ..db.settings import NoCorpusDatabase
from ..languages import primary_language

logger = logging.getLogger(__name__)

EPISODE_FINGERPRINTS_FILE = "episode_fingerprints.json"


@dataclass
class IndexRunStats:
    """Counters from one ``index_corpus`` run."""

    episodes_scanned: int = 0
    episodes_skipped_unchanged: int = 0
    episodes_reindexed: int = 0
    vectors_upserted: int = 0
    # RFC-118: backbone-delta-said-unchanged but the index fingerprint re-embedded (drift
    # signal between the two "what changed" definitions; observational).
    backbone_disagreements: int = 0
    errors: List[str] = field(default_factory=list)
    #: The run gave up waiting for another update's index lock, so it built nothing.
    lock_gave_up: bool = False


def _embedding_dim(model_id: str) -> int:
    resolved = ModelRegistry.resolve_evidence_model_id(model_id)
    caps = ModelRegistry.get_capabilities(resolved)
    if caps.embedding_dim is not None:
        return int(caps.embedding_dim)
    return 384


def _resolve_index_dir(output_dir: str, cfg: config.Config) -> Path:
    out = Path(output_dir)
    raw = cfg.vector_index_path
    if raw:
        p = Path(raw)
        if not p.is_absolute():
            p = out / p
        return p.resolve()
    return (out / "search").resolve()


def _load_metadata_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            return cast(Dict[str, Any], json.loads(text))
        import yaml

        data = yaml.safe_load(text)
        return cast(Dict[str, Any], data) if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Skip unreadable metadata %s: %s", path, exc)
        return None


def _gi_path(episode_root: Path, metadata_path: Path, doc: Dict[str, Any]) -> Path:
    gi = doc.get("grounded_insights")
    if isinstance(gi, dict):
        rel = gi.get("artifact_path")
        if isinstance(rel, str) and rel.strip():
            p = (episode_root / rel.strip()).resolve()
            if p.is_file():
                return p
    return Path(_determine_gi_path(str(metadata_path))).resolve()


def _kg_path(episode_root: Path, metadata_path: Path, doc: Dict[str, Any]) -> Path:
    kg = doc.get("knowledge_graph")
    if isinstance(kg, dict):
        rel = kg.get("artifact_path")
        if isinstance(rel, str) and rel.strip():
            p = (episode_root / rel.strip()).resolve()
            if p.is_file():
                return p
    return Path(_determine_kg_path(str(metadata_path))).resolve()


def _transcript_path(episode_root: Path, doc: Dict[str, Any]) -> Optional[Path]:
    content = doc.get("content") or {}
    rel = content.get("transcript_file_path")
    if not isinstance(rel, str) or not rel.strip():
        return None
    # ANALYSIS: search chunks and enrich-edges SPOKEN_BY must share the coordinate space GI
    # computed quote char_start in (#974), so the ad-free base wins and a pre-#974 corpus
    # falls back to raw. The precedence lives in one place now (#2170).
    resolved = resolve_text_path(episode_root, rel.strip(), purpose=TranscriptPurpose.ANALYSIS)
    return resolved.resolve() if resolved is not None else None


def _seconds_ms(seg: Dict[str, Any], key_s: str, key_ms: str) -> Optional[int]:
    # Half-up, as corpus.segments stores a time (document_cut.seconds_to_ms): truncating put a
    # chunk 1 ms early against the rows' build. A millisecond time is rounded on its own scale.
    ms = ms_half_up(seg.get(key_ms))
    return ms if ms is not None else seconds_to_ms(seg.get(key_s))


def _chunk_timestamps_from_segments(
    episode_root: Path, doc: Dict[str, Any]
) -> Optional[List[Dict[str, Any]]]:
    """Char span -> time for the body the chunks are cut from, from that body's own segments.

    Transcript chunks took their time only from ``summary.timestamps``, which the pipeline does not
    write, so every chunk on prod was indexed at 0 ms (operator 2026-10-10) while the timed
    transcript sat beside it. ``load_transcript`` returns the same ANALYSIS body
    ``_transcript_path`` resolves, with the segments that belong to it. Spans: the segments' own
    char offsets (the ad-free base) or cumulative lengths when they line up
    (``transcript_spans._segment_char_spans``, the mapping GI times quotes with); otherwise each
    segment's text found in order in the body (a raw transcript puts separators between
    segments).
    """
    rel = (doc.get("content") or {}).get("transcript_file_path")
    if not isinstance(rel, str) or not rel.strip():
        return None
    body = load_transcript(episode_root, rel.strip(), purpose=TranscriptPurpose.ANALYSIS)
    return body_timestamps(body.text, body.segments)


def source_body_timestamps(source_path: Path, text: str) -> Optional[List[Dict[str, Any]]]:
    """The same, for a source-language body: its own ``<base>.segments.json`` beside it."""
    sidecar = Path(os.path.splitext(str(source_path))[0] + ".segments.json")
    try:
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    segments = raw.get("segments") if isinstance(raw, dict) else raw
    return body_timestamps(text, segments if isinstance(segments, list) else None)


def body_timestamps(
    text: str, segments: Optional[List[Dict[str, Any]]]
) -> Optional[List[Dict[str, Any]]]:
    """Char span -> time for ``text`` from its own ``segments``, in the chunker's shape."""
    from podcast_scraper.transcript_spans import _segment_char_spans

    if not text or not segments:
        return None
    spans = _segment_char_spans(text, segments)
    if spans is None:
        spans, cursor = [], 0
        for seg in segments:
            said = (seg.get("text") or "").strip() if isinstance(seg, dict) else ""
            at = text.find(said, cursor) if said else -1
            if at >= 0:
                spans.append((at, at + len(said), seg))
                cursor = at + len(said)
    out: List[Dict[str, Any]] = []
    for start, end, seg in spans:
        start_ms, end_ms = _seconds_ms(seg, "start", "start_ms"), _seconds_ms(seg, "end", "end_ms")
        if start_ms is not None and end_ms is not None and end > start:
            out.append(
                {"char_start": start, "char_end": end, "start_ms": start_ms, "end_ms": end_ms}
            )
    return out or None


def _filter_rows_by_doc_types(
    rows: List[Tuple[str, str, Dict[str, Any]]],
    allowed: Optional[Set[str]],
) -> List[Tuple[str, str, Dict[str, Any]]]:
    if not allowed:
        return rows
    out: List[Tuple[str, str, Dict[str, Any]]] = []
    for doc_id, text, meta in rows:
        dt = meta.get("doc_type")
        if isinstance(dt, str) and dt in allowed:
            out.append((doc_id, text, meta))
    return out


def kg_topic_embed_text(props: Dict[str, Any]) -> Optional[str]:
    """A KG Topic's text as the index embeds it: its label, then its description if any, joined by
    a space. Public: news topic rows (``news_aux``) and Common's theme builder embed the same text
    as the podcast ``kg_topic`` rows."""
    parts: List[str] = []
    label = props.get("label")
    if isinstance(label, str) and label.strip():
        parts.append(label.strip())
    desc = props.get("description")
    if isinstance(desc, str) and desc.strip():
        parts.append(desc.strip())
    return " ".join(parts) if parts else None


#: The old private name, kept for its callers.
_kg_embed_text_topic = kg_topic_embed_text


def _kg_entity_kind_for_meta(props: Dict[str, Any]) -> Optional[str]:
    """person|organization for index metadata."""
    k = props.get("kind")
    if k == "org":
        return "organization"
    if k == "person":
        return "person"
    ek = props.get("entity_kind")
    return ek if isinstance(ek, str) else None


def _kg_embed_text_entity(props: Dict[str, Any]) -> Optional[str]:
    """Concatenate Entity name, optional distinct label, and description for embedding."""
    parts: List[str] = []
    name = props.get("name")
    if isinstance(name, str) and name.strip():
        parts.append(name.strip())
    lab = props.get("label")
    if isinstance(lab, str) and lab.strip():
        nm = (name or "").strip()
        if not nm or lab.strip().casefold() != nm.casefold():
            parts.append(lab.strip())
    desc = props.get("description")
    if isinstance(desc, str) and desc.strip():
        parts.append(desc.strip())
    return " ".join(parts) if parts else None


def _kg_vector_row(
    nt: Any,
    nid: str,
    props: Dict[str, Any],
    scope_tag: str,
    episode_id: str,
    feed_id: Any,
    published: Any,
) -> Optional[Tuple[str, str, Dict[str, Any]]]:
    """The vector row of one KG node of type ``nt`` (KG 2.x names), or ``None`` when it has none
    (not a Topic or entity node, or no text). The one place a node becomes a row: the file build
    and ``search.rows_source`` both call it."""
    if nt == "Topic":
        ktext = _kg_embed_text_topic(props)
        if not ktext:
            return None
        return (
            f"kg_topic:{scope_tag}:{nid}",
            ktext,
            {
                "doc_type": "kg_topic",
                "episode_id": episode_id,
                "feed_id": feed_id,
                "publish_date": published,
                "source_id": nid,
            },
        )
    if nt not in ("Entity", "Person", "Organization", "Object"):
        return None
    # RFC-097: v1.x Entity + v2.0 Person/Organization all index as kg_entity.
    ktext = _kg_embed_text_entity(props)
    if not ktext:
        return None
    if nt == "Person":
        ek: Optional[str] = "person"
    elif nt == "Organization":
        ek = "organization"
    elif nt == "Object":
        # v2.1 (#2057). Without this an Object indexed with kind=None, so a
        # kind-filtered search silently could not reach it.
        ek = "object"
    else:
        ek = _kg_entity_kind_for_meta(props)
    return (
        f"kg_entity:{scope_tag}:{nid}",
        ktext,
        {
            "doc_type": "kg_entity",
            "episode_id": episode_id,
            "feed_id": feed_id,
            "publish_date": published,
            "source_id": nid,
            "entity_kind": ek if isinstance(ek, str) else None,
        },
    )


def _kg_vector_rows_from_path(
    kg_disk: Path,
    scope_tag: str,
    episode_id: str,
    feed_id: Any,
    published: Any,
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Parse ``kg.json`` and return vector rows for Topic and Entity nodes only."""
    rows: List[Tuple[str, str, Dict[str, Any]]] = []
    try:
        kg_artifact = cast(
            Dict[str, Any], kg_as_v3(json.loads(kg_disk.read_text(encoding="utf-8")))
        )
    except Exception as exc:
        logger.warning("Skip kg.json %s: %s", kg_disk, exc)
        return rows
    for n in kg_artifact.get("nodes") or []:
        if not isinstance(n, dict):
            continue
        nid = n.get("id")
        if not isinstance(nid, str):
            continue
        raw_props = n.get("properties")
        props = raw_props if isinstance(raw_props, dict) else {}
        row = _kg_vector_row(n.get("type"), nid, props, scope_tag, episode_id, feed_id, published)
        if row is not None:
            rows.append(row)
    return rows


def _scope_display_titles(
    doc: Dict[str, Any], ep: Dict[str, Any], feed: Dict[str, Any]
) -> tuple[str, str]:
    """Episode and feed titles copied onto every vector row for search UI labels.

    Prefers nested ``episode.title`` / ``feed.title`` (pipeline metadata). Falls back to
    flat ``episode_title`` / ``feed_name`` (eval or legacy shapes).
    """
    et_raw = ep.get("title")
    if isinstance(et_raw, str) and et_raw.strip():
        episode_title = et_raw.strip()
    else:
        flat = doc.get("episode_title")
        episode_title = flat.strip() if isinstance(flat, str) and flat.strip() else ""

    ft_raw = feed.get("title")
    if isinstance(ft_raw, str) and ft_raw.strip():
        feed_title = ft_raw.strip()
    else:
        flat_f = doc.get("feed_name")
        feed_title = flat_f.strip() if isinstance(flat_f, str) and flat_f.strip() else ""

    return episode_title, feed_title


def _indexed_text_language(
    episode_root: Path, metadata_path: Path, doc: Dict[str, Any]
) -> Optional[str]:
    """The language of the transcript text this episode will be INDEXED from (S2.9).

    Not simply the episode's language: what matters is the language of the body the chunker
    read. A translated episode's transcript resolves to the translation (D-38), so its chunks are
    English and belong in the vector-bearing tier — routing them by the episode's SOURCE
    language would exile a perfectly good English translation from semantic search, which is
    the opposite of what the arc is for.

    UNDER D-44 THERE IS NOTHING TO INFER. The ANALYSIS body is the canonical ``<base>.txt`` (or
    its ad-free derivative), and that file always holds the analysis language: ASR wrote English
    there on an English episode, and translation's atomic swap put English there on a translated
    one. So the chunks this function labels are English, full stop.

    This used to RESOLVE the transcript and inspect the resulting filename for an ``.en`` suffix, to
    work out whether it had read a translation. That inference is what went wrong twice: first by
    building ``english_transcript_relpath(resolved)`` on an already-resolved path and testing a name
    that can never exist (``ep1.en.adfree<base>.txt``), then by reading the suffix stack. Measured
    2026-09-30: a successfully translated Spanish episode's chunks came from the English render and
    were labelled ``es``, so ``_split_segments_by_language`` dropped their embeddings into the
    vector-less tier and the episode was findable by neither semantic search nor its own language —
    invisible, because both the chunking and the upsert "succeeded".

    The SOURCE-language layer is labelled separately, by the caller that deliberately resolved the
    source body and therefore knows its language without asking a filename.

    IT VERIFIES THE SWAP RATHER THAN ASSUMING IT. An episode whose swap never happened still has a
    SOURCE-language ``<base>.txt`` — a pending or failed translation — and labelling that English
    would file Spanish text in the English vector tier, which is the very bug this function exists
    to prevent, reached from the other direction. So the episode's own language is returned unless
    the tagged source body proves the swap completed.

    That check is one `os.path.isfile`, and it is deliberately NOT delegated to an upstream
    "unusable episode" marker: the indexer can establish the fact cheaply and locally, and a reader
    that trusts a guarantee it could have verified is how the first version of this went wrong.
    """
    from ..languages import TARGET_LANGUAGE
    from ..translation.artifacts import translation_swap_happened

    ep = doc.get("episode") or {}
    feed = doc.get("feed") or {}
    language = ep.get("language") or feed.get("language")
    normalized = primary_language(language) or None
    # `None` STAYS `None`: most of the corpus predates language resolution, and claiming the target
    # language for an episode nobody resolved asserts something unmeasured — the distinction
    # `language_source` exists to keep. The router already treats an unlabelled row as English, so
    # the routing is identical; only the honesty of the recorded value differs.
    if not normalized or normalized == TARGET_LANGUAGE:
        return normalized

    content = doc.get("content") or {}
    rel = content.get("transcript_file_path")
    if isinstance(rel, str) and rel.strip():
        if translation_swap_happened(rel.strip(), str(episode_root), normalized):
            return TARGET_LANGUAGE
    return normalized


#: Suffix that makes a source-layer chunk id distinct from its English sibling. LanceDB merges
#: on id, so without this the second chunk set would OVERWRITE the first (RFC-124 §6.2). English
#: ids stay byte-identical so stored `source_segment_id` references keep resolving.
_SOURCE_LAYER_ID_SUFFIX = "src"

#: Marks a chunk as belonging to the SOURCE-language second layer, whose `char_start`/`char_end`
#: index the source text rather than the analysis body.
#:
#: An explicit marker rather than a language comparison, because "non-English" is the WRONG
#: discriminator: an UNTRANSLATED Spanish episode's chunks are Spanish AND are the analysis
#: space, since the analysis body is the only body. What downstream consumers need to know is
#: "are these offsets comparable with GI's", and only this says that. Absent means analysis,
#: which is correct for every row in every index built before this field existed.
INDEX_LAYER_KEY = "index_layer"
INDEX_LAYER_SOURCE = "source"


def is_source_layer_chunk(meta: Mapping[str, Any]) -> bool:
    """True when this chunk's char offsets are in the SOURCE-language coordinate space.

    The one predicate the quote-offset verifier, the transcript lift and the insight linker all
    use, so "which rows are not comparable with GI's offsets" has a single answer. Reading the
    id suffix would work too and is what this replaces — but only the callers that happen to
    hold the doc_id, and the lift path does not.
    """
    return meta.get(INDEX_LAYER_KEY) == INDEX_LAYER_SOURCE


def is_source_layer_id(doc_id: str) -> bool:
    """True when ``doc_id`` names a source-layer chunk (``…:src``). The LanceDB tables store no
    :data:`INDEX_LAYER_KEY`, so a served hit takes its marker from its id."""
    return doc_id.endswith(f":{_SOURCE_LAYER_ID_SUFFIX}")


def _source_layer_body(
    episode_root: Path, doc: Dict[str, Any], indexed_language: Optional[str]
) -> "Optional[tuple[Path, str]]":
    """``(path, language)`` of the SOURCE-language body to index as a second layer, or ``None``.

    RFC-124 §6.2: "Tier-1 chunks are built from the source-language transcript *and* the English
    analysis transcript, both keyed to the same episode_slug. A Greek query matches the Greek
    chunks lexically; an English query matches the English chunks." The English half shipped;
    this is the other half, without which Goal 6 ("an episode findable in the language it was
    spoken in") is false for every translated episode — the English-first precedence (D-38)
    cannot deliver it by construction, because it resolves AWAY from the source language.

    Returns ``None`` — one layer only — in every case where a second layer would be a duplicate
    or a lie:

    * the episode has no recorded language, or it is English: there is no second language.
    * ``indexed_language`` is not ``en``: the primary pass already indexed the source language,
      so a second pass would chunk the same body twice under two ids.
    * the source body is missing, or resolves to the same file the primary pass read.
    """
    if indexed_language != "en":
        return None
    ep = doc.get("episode") or {}
    feed = doc.get("feed") or {}
    raw = ep.get("language") or feed.get("language")
    source_language = primary_language(raw)
    if not source_language or source_language == "en":
        return None

    content = doc.get("content") or {}
    rel = content.get("transcript_file_path")
    if not isinstance(rel, str) or not rel.strip():
        return None

    from ..workflow.transcript_resolution import resolve_source_language_text_path

    path = resolve_source_language_text_path(episode_root, rel.strip(), source_language)
    if path is None:
        return None
    primary = _transcript_path(episode_root, doc)
    if primary is not None and path.resolve() == primary.resolve():
        # Defensive: if the two resolvers ever agree, indexing twice would double every chunk
        # under two ids rather than adding a layer.
        return None
    return path.resolve(), source_language


def _attach_grounding_confidence(
    rows: List[Tuple[str, str, Dict[str, Any]]],
    episode_root: Path,
    metadata_path: Path,
    doc: Dict[str, Any],
) -> None:
    """Copy each insight node's GI 4.0 ``grounding_confidence`` onto its row's metadata, so the
    index stores it (#2521). An insight whose node carries none keeps no key."""
    pending = [
        meta
        for _, _, meta in rows
        if meta.get("doc_type") == "insight"
        and meta.get("grounding_confidence") is None
        and isinstance(meta.get("source_id"), str)
    ]
    if not pending:
        return
    gi_disk = _gi_path(episode_root, metadata_path, doc)
    if not gi_disk.is_file():
        return
    try:
        artifact = cast(
            Dict[str, Any], gi_read_view(json.loads(gi_disk.read_text(encoding="utf-8")))
        )
    except Exception as exc:
        logger.warning("Skip gi.json grounding confidence %s: %s", gi_disk, exc)
        return
    by_id: Dict[str, float] = {}
    for node in artifact.get("nodes") or []:
        if not isinstance(node, dict) or node.get("type") != "Insight":
            continue
        props = node.get("properties")
        conf = props.get("grounding_confidence") if isinstance(props, dict) else None
        if isinstance(conf, (int, float)) and not isinstance(conf, bool):
            by_id[str(node.get("id"))] = float(conf)
    for meta in pending:
        conf = by_id.get(meta["source_id"])
        if conf is not None:
            meta["grounding_confidence"] = conf


def chunked_bodies(
    episode_root: Path,
    metadata_path: Path,
    doc: Dict[str, Any],
    rows: List[Tuple[str, str, Dict[str, Any]]],
) -> List[Any]:
    """The bodies :func:`_collect_docs_for_episode` chunked into ``rows``, as
    ``db.search_chunks_writer.ChunkedBody`` (the file, the exact text read, each chunk's id and
    span): the analysis body, and for a translated episode the source-language layer."""
    from podcast_scraper.db.search_chunks_writer import ChunkedBody, ChunkSpan

    def spans(source_layer: bool) -> List[Any]:
        return [
            ChunkSpan(doc_id, int(meta["char_start"]), int(meta["char_end"]))
            for doc_id, _, meta in rows
            if meta.get("doc_type") == "transcript"
            and (meta.get(INDEX_LAYER_KEY) == INDEX_LAYER_SOURCE) == source_layer
            and meta.get("char_start") is not None
            and meta.get("char_end") is not None
        ]

    bodies: List[Any] = []
    candidates: List[Tuple[Optional[Path], List[Any]]] = [
        (_transcript_path(episode_root, doc), spans(False))
    ]
    layer = _source_layer_body(
        episode_root, doc, _indexed_text_language(episode_root, metadata_path, doc)
    )
    candidates.append((layer[0] if layer else None, spans(True)))
    for path, found in candidates:
        if path is None or not found:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        bodies.append(ChunkedBody(path, text, found))
    return bodies


def _episode_text_rows(
    scope_tag: str,
    episode_id: str,
    feed_id: Any,
    published: Any,
    *,
    title: Any,
    description: Any,
    short_summary: Any,
    bullets: Any,
    title_original: Any = None,
    description_original: Any = None,
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """The episode-level metadata rows: title, description, short summary, then one per summary
    bullet, each only when it has text. A bullet's id is its index in ``bullets`` as given, empty
    ones included. The one place these become rows: the file build and ``search.rows_source`` both
    call it. A translated episode's source title and description (#2776) follow its English ones
    as rows of the same kind, so a search in the original language finds it."""
    rows: List[Tuple[str, str, Dict[str, Any]]] = []
    for doc_type, matched_field, source_id, raw, suffix in (
        ("episode_title", "title", episode_id, title, ""),
        ("episode_title", "title_original", episode_id, title_original, ":original"),
        ("episode_description", "description", episode_id, description, ""),
        (
            "episode_description",
            "description_original",
            episode_id,
            description_original,
            ":original",
        ),
        ("summary_short", "summary", "short_summary", short_summary, ""),
    ):
        if isinstance(raw, str) and raw.strip():
            rows.append(
                (
                    f"{doc_type}:{scope_tag}{suffix}",
                    raw.strip(),
                    {
                        "doc_type": doc_type,
                        "matched_field": matched_field,
                        "episode_id": episode_id,
                        "feed_id": feed_id,
                        "publish_date": published,
                        "source_id": source_id,
                    },
                )
            )
    if isinstance(bullets, list):
        for i, b in enumerate(bullets):
            if isinstance(b, str) and b.strip():
                rows.append(
                    (
                        f"bullet:{scope_tag}:{i}",
                        b.strip(),
                        {
                            "doc_type": "summary",
                            "matched_field": "summary_bullet",
                            "episode_id": episode_id,
                            "feed_id": feed_id,
                            "publish_date": published,
                            "source_id": str(i),
                        },
                    )
                )
    return rows


def _transcript_chunk_rows(
    text: str,
    scope_tag: str,
    episode_id: str,
    feed_id: Any,
    published: Any,
    *,
    language: Optional[str],
    target_tokens: int,
    overlap_tokens: int,
    timestamps: Optional[List[Dict[str, Any]]],
    source_layer: bool = False,
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """``text`` chunked into transcript rows, the analysis layer or (``source_layer``) the
    source-language one. The one place a chunk becomes a row: the file build and
    ``search.rows_source`` both call it."""
    rows: List[Tuple[str, str, Dict[str, Any]]] = []
    for ch in chunk_transcript(
        text,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        timestamps=timestamps,
    ):
        meta: Dict[str, Any] = {
            "doc_type": "transcript",
            "episode_id": episode_id,
            "feed_id": feed_id,
            "publish_date": published,
            "language": language,
        }
        if source_layer:
            meta[INDEX_LAYER_KEY] = INDEX_LAYER_SOURCE
        meta.update(
            {
                "source_id": str(ch.chunk_index),
                "char_start": ch.char_start,
                "char_end": ch.char_end,
                "timestamp_start_ms": ch.timestamp_start_ms,
                "timestamp_end_ms": ch.timestamp_end_ms,
            }
        )
        suffix = f":{_SOURCE_LAYER_ID_SUFFIX}" if source_layer else ""
        rows.append((f"chunk:{scope_tag}:{ch.chunk_index}{suffix}", ch.text, meta))
    return rows


def _collect_docs_for_episode(  # noqa: C901
    episode_root: Path,
    metadata_path: Path,
    doc: Dict[str, Any],
    *,
    target_tokens: int,
    overlap_tokens: int,
    metadata_relative_path: str,
) -> List[Tuple[str, str, Dict[str, Any]]]:
    rows: List[Tuple[str, str, Dict[str, Any]]] = []
    ep = doc.get("episode") or {}
    feed = doc.get("feed") or {}
    episode_id = ep.get("episode_id")
    raw_feed_id = feed.get("feed_id")
    feed_norm = normalize_feed_id(raw_feed_id)
    published = ep.get("published_date")
    # S2.9: the language of the TEXT being indexed. A translated episode's transcript rows are
    # the ENGLISH render (the resolver serves the translation first by D-38), so they index as
    # English
    # and keep their vector; only an episode whose served text is still its source language
    # routes to the vector-less tier. Falls back to the feed's declared language for artifacts
    # written before per-episode language existed, which is the same fallback the API uses.
    chunk_language = _indexed_text_language(episode_root, metadata_path, doc)
    if not isinstance(episode_id, str) or not episode_id:
        return _rows_with_text_metadata(rows)

    scope_tag = vector_doc_scope_tag(feed_norm, episode_id)
    rows.extend(
        stage_hooks.index_rows(
            episode_root,
            metadata_path,
            doc,
            scope_tag=scope_tag,
            episode_id=episode_id,
            raw_feed_id=raw_feed_id,
            published=published,
        )
    )

    kg_disk = _kg_path(episode_root, metadata_path, doc)
    if kg_disk.is_file():
        rows.extend(
            _kg_vector_rows_from_path(kg_disk, scope_tag, episode_id, raw_feed_id, published)
        )

    # Episode-level metadata as searchable documents (title / description /
    # summary short_summary). Each is one row per episode, unlike summary
    # bullets (one per bullet) and transcript chunks (many per episode).
    # These carry ``matched_field`` in metadata so the client can render
    # "matched: Title / Description / Summary" chips next to the hit.
    summary = doc.get("summary")
    chunk_ts: Optional[List[Dict[str, Any]]] = None
    if isinstance(summary, dict):
        ts_raw = summary.get("timestamps")
        if isinstance(ts_raw, list):
            chunk_ts = [cast(Dict[str, Any], x) for x in ts_raw if isinstance(x, dict)]
    summary_block: Dict[str, Any] = summary if isinstance(summary, dict) else {}
    # English as the rows serve it (#2776): the same function over the translation file.
    from podcast_scraper.translation.english import episode_translation, with_english

    source_title = ep.get("title")
    source_description = ep.get("description")
    title, english_attrs = with_english(
        source_title if isinstance(source_title, str) else "",
        {"description": source_description} if isinstance(source_description, str) else {},
        episode_translation(metadata_path, doc),
    )
    rows.extend(
        _episode_text_rows(
            scope_tag,
            episode_id,
            raw_feed_id,
            published,
            title=title or source_title,
            description=english_attrs.get("description", source_description),
            short_summary=prose_summary(summary_block) or summary_block.get("short_summary"),
            bullets=summary_block.get("bullets") or [],
            title_original=english_attrs.get("title_original"),
            description_original=english_attrs.get("description_original"),
        )
    )

    tpath = _transcript_path(episode_root, doc)
    if tpath is not None:
        try:
            ttext = tpath.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning("Transcript read failed %s: %s", tpath, exc)
            ttext = ""
        if ttext.strip():
            rows.extend(
                _transcript_chunk_rows(
                    ttext,
                    scope_tag,
                    episode_id,
                    raw_feed_id,
                    published,
                    language=chunk_language,
                    target_tokens=target_tokens,
                    overlap_tokens=overlap_tokens,
                    timestamps=chunk_ts or _chunk_timestamps_from_segments(episode_root, doc),
                )
            )

    # RFC-124 §6.2, the source layer. Emitted only for a TRANSLATED episode (see
    # `_source_layer_body`), so an English or untranslated episode produces byte-identical rows
    # to before this block existed.
    #
    # THREE THINGS DOWNSTREAM MUST NOT DO WITH THESE ROWS, all keyed off `language`:
    #   - embed them into the dense tier (the router drops the vector — S2.9),
    #   - count their char offsets as analysis-space (the quote-offset verifier skips them),
    #   - lift them as evidence under an English insight (the lift path skips them).
    # Their char offsets index the SOURCE text, which shares nothing with the English body but
    # the audio timeline.
    source_layer = _source_layer_body(episode_root, doc, chunk_language)
    if source_layer is not None:
        source_path, source_language = source_layer
        try:
            stext = source_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning("Source-language transcript read failed %s: %s", source_path, exc)
            stext = ""
        if stext.strip():
            rows.extend(
                _transcript_chunk_rows(
                    stext,
                    scope_tag,
                    episode_id,
                    raw_feed_id,
                    published,
                    language=source_language,
                    target_tokens=target_tokens,
                    overlap_tokens=overlap_tokens,
                    # Its OWN segments: the source body's char offsets index the source text, so
                    # only that text's segments can turn them into time (operator 2026-10-10).
                    timestamps=source_body_timestamps(source_path, stext) or chunk_ts,
                    source_layer=True,
                )
            )

    _attach_grounding_confidence(rows, episode_root, metadata_path, doc)
    episode_title, feed_title = _scope_display_titles(doc, ep, feed)
    for _, _, meta in rows:
        meta["source_metadata_relative_path"] = metadata_relative_path
        if episode_title:
            meta["episode_title"] = episode_title
        if feed_title:
            meta["feed_title"] = feed_title
    return _rows_with_text_metadata(rows)


def _meta_with_text(base: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Sidecar metadata including embedded text for CLI display (#484)."""
    out = dict(base)
    out["text"] = text
    return out


def _rows_with_text_metadata(
    rows: List[Tuple[str, str, Dict[str, Any]]],
) -> List[Tuple[str, str, Dict[str, Any]]]:
    return [(doc_id, text, _meta_with_text(meta, text)) for doc_id, text, meta in rows]


def _warn_if_zero_vectors_built(stats: IndexRunStats) -> None:
    """Log clearly when episodes were processed but no vectors were upserted."""
    if stats.episodes_scanned == 0 or stats.vectors_upserted > 0:
        return
    if stats.episodes_skipped_unchanged == stats.episodes_scanned:
        return
    hint = (
        "Indexing uses allow_download=False for embeddings; weights must be cached already. "
        "Run `make preload-ml-models` without SKIP_GIL=1 (or ensure vector_embedding_model "
        "matches a cached sentence-transformers checkpoint). Align HF_HUB_CACHE with preload "
        "if you set it explicitly."
    )
    if stats.errors:
        logger.error(
            "Vector index built 0 new vectors (scanned %d episode(s), %d skipped unchanged). "
            "%s First error: %s",
            stats.episodes_scanned,
            stats.episodes_skipped_unchanged,
            hint,
            stats.errors[0],
        )
    else:
        logger.warning(
            "Vector index built 0 new vectors (scanned %d episode(s)) with no error list entries; "
            "check vector_index_types or empty extractable docs. %s",
            stats.episodes_scanned,
            hint,
        )


def index_corpus(
    output_dir: str,
    cfg: config.Config,
    *,
    rebuild: bool = False,
    backbone_changed_relpaths: Optional[set] = None,
    lock_held: bool = False,
) -> IndexRunStats:
    """Scan episode metadata under *output_dir*, embed documents, build the LanceDB index.

    When *output_dir* contains a ``feeds/`` directory (multi-feed corpus parent),
    discovers ``**/metadata/*.metadata.{json,yaml}`` recursively. Otherwise scans
    ``<output_dir>/metadata/`` only. Artifact paths in metadata are resolved relative
    to each file's episode root (parent of ``metadata/``). Fingerprint keys and
    vector row ids are scoped by ``(feed_id, episode_id)`` when ``feed_id`` is set
    (GitHub #505).

    Args:
        output_dir: Single-feed output root or multi-feed corpus parent.
        cfg: Config with ``vector_*`` fields and embedding model id.
        rebuild: If True, delete the index directory and rebuild from scratch.
        backbone_changed_relpaths: Corpus-root-relative metadata paths the RFC-118
            backbone delta marked changed; ``None`` when no delta was computed.
            Observational — drives the drift stat, not the skip decision.
        lock_held: The caller already holds the index write lock
            (:func:`hold_index_write_lock`, the nightly chain's index link). A second lock on
            it would wait for the caller itself.

    Returns:
        Aggregate run statistics (non-fatal errors are listed in ``errors``).
    """
    stats = IndexRunStats()
    out = Path(output_dir)
    if lock_held:
        return _index_corpus_locked(out, cfg, stats, rebuild, backbone_changed_relpaths)
    # ONE WRITER AT A TIME. A pipeline run's post-run update (a subprocess) and the API's
    # POST /api/index/rebuild (a thread in another process) both write this index, and nothing
    # stopped them overlapping — the API's rebuild gate is per-process. Each now waits for the
    # other; the second one then finds most episodes unchanged and is quick.
    lock = _index_write_lock(out)
    try:
        lock.acquire(timeout=0)
    except Timeout:
        wait = _index_lock_wait_seconds()
        logger.info(
            "index: another index update holds %s; waiting up to %.0fs", lock.lock_file, wait
        )
        try:
            lock.acquire(timeout=wait)
        except Timeout:
            msg = f"index: gave up after {wait:.0f}s waiting for {lock.lock_file}"
            logger.warning(msg)
            stats.errors.append(msg)
            stats.lock_gave_up = True
            return stats
    try:
        return _index_corpus_locked(out, cfg, stats, rebuild, backbone_changed_relpaths)
    finally:
        lock.release()


#: How long an index update waits for another one to finish (``PODCAST_INDEX_LOCK_WAIT_SECONDS``).
DEFAULT_INDEX_LOCK_WAIT_SECONDS = 7200.0


def _index_lock_wait_seconds() -> float:
    raw = os.environ.get("PODCAST_INDEX_LOCK_WAIT_SECONDS", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_INDEX_LOCK_WAIT_SECONDS
    except ValueError:
        return DEFAULT_INDEX_LOCK_WAIT_SECONDS
    return value if value >= 0 else DEFAULT_INDEX_LOCK_WAIT_SECONDS


def _index_write_lock(out: Path) -> FileLock:
    search_dir = out / "search"
    search_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(str(search_dir / ".index-write.lock"))


def hold_index_write_lock(output_dir: str, *, wait: Optional[float] = None) -> Optional[int]:
    """Take the index write lock on a descriptor of its own; return it, or None on a give-up.

    The same ``flock`` as :func:`_index_write_lock`'s, so each excludes the other, but held by a
    bare descriptor: the nightly chain's index link keeps it across the exec to the derive link
    (RFC-145 §3), and a ``FileLock`` is released by filelock's ``atexit`` handler, which the exec
    runs. The descriptor is not inheritable; the caller closes it to release the lock. Waits up
    to ``wait`` seconds (default ``PODCAST_INDEX_LOCK_WAIT_SECONDS``)."""
    search_dir = Path(output_dir) / "search"
    search_dir.mkdir(parents=True, exist_ok=True)
    path = search_dir / ".index-write.lock"
    limit = _index_lock_wait_seconds() if wait is None else wait
    deadline = time.monotonic() + limit
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    waiting = False
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            left = deadline - time.monotonic()
            if left <= 0:
                os.close(fd)
                logger.warning("index: gave up after %.0fs waiting for %s", limit, path)
                return None
            if not waiting:
                logger.info(
                    "index: another index update holds %s; waiting up to %.0fs", path, limit
                )
                waiting = True
            time.sleep(min(1.0, left))


def _index_corpus_locked(
    out: Path,
    cfg: config.Config,
    stats: IndexRunStats,
    rebuild: bool,
    backbone_changed_relpaths: Optional[set],
) -> IndexRunStats:
    # ADR-099 / #995: the single search index is the LanceDB two-tier index. It is built from
    # the corpus rows (nf-w-public-search; the operator, 2026-11-28), incrementally by their
    # ``index_fingerprints``. The builder upserts idempotently (merge on id).
    from .hybrid_search import lance_index_dir
    from .two_tier_indexer import _fingerprints_path  # lazy: avoids indexer<->two_tier cycle
    from .two_tier_rows import build_index_from_corpus_rows, config_build_settings

    lance_path = lance_index_dir(out)
    if rebuild:
        if lance_path.exists():
            shutil.rmtree(lance_path, ignore_errors=True)
        # The rows build reads its fingerprints from ``index_fingerprints`` and treats an index
        # with no meta as fresh, so the removal below is enough for it too.
        # #1865: the per-episode fingerprint sidecar lives BESIDE the index
        # (``lance_path.parent/episode_fingerprints.json``), so ``rmtree(lance_path)`` leaves it in
        # place. ``build_two_tier_index`` would then load it (``index_corpus`` never passes
        # ``drop_existing``, so ``clear_requested`` is False), match every episode's fingerprint,
        # skip them all, and write no rows — a delete-then-guaranteed-no-op that took prod search
        # down (``--rebuild`` -> EXIT_NO_ARTIFACTS, index gone). Remove the sidecar so a rebuild
        # is a true from-scratch rebuild. Unconditional (not gated on the index dir existing) so it
        # recovers the orphaned-sidecar state — index already deleted, stale fingerprints stranded.
        _fingerprints_path(lance_path).unlink(missing_ok=True)
        # The doc_id -> meta sidecar (metadata.json) is the OTHER neighbor file that survives a bare
        # rmtree; clear it too so "rebuild" is genuinely from-scratch, not index+fingerprints only.
        (lance_path.parent / "metadata.json").unlink(missing_ok=True)
    try:
        tt = build_index_from_corpus_rows(
            out,
            lance_path,
            **config_build_settings(cfg),
            allow_download=False,
            backbone_changed_relpaths=backbone_changed_relpaths,
        )
    except NoCorpusDatabase:
        # A process with no corpus database is misconfigured: it fails, it does not skip.
        raise
    except Exception as exc:  # non-fatal: callers (maybe_index_corpus) log + continue
        stats.errors.append(f"two-tier index build: {exc}")
        return stats
    stats.episodes_scanned = tt.episodes
    # D8: the two-tier builder now skips re-embedding UNCHANGED episodes. Reflect the real split so
    # the stat + the "0 new vectors" warning below are accurate (previously always 0 = dead metric).
    stats.episodes_skipped_unchanged = tt.episodes_skipped_unchanged
    stats.episodes_reindexed = tt.episodes - tt.episodes_skipped_unchanged
    stats.vectors_upserted = tt.segments + tt.insights + tt.aux
    stats.backbone_disagreements = tt.backbone_disagreements
    if stats.backbone_disagreements:
        logger.info(
            "index/backbone drift: %d episode(s) the backbone delta called unchanged were "
            "re-embedded by the index fingerprint (model change or fingerprint drift)",
            stats.backbone_disagreements,
        )
    _warn_if_zero_vectors_built(stats)
    return stats


def maybe_index_corpus(
    output_dir: str,
    cfg: config.Config,
    *,
    backbone_changed_relpaths: Optional[Sequence[str]] = None,
) -> bool:
    """Build the corpus vector index when ``vector_search`` is enabled; log failures only.
    Returns whether an index build ran and completed (False when it is skipped or off).

    Runs in the SUBPROCESS-ISOLATED path (``run_index_in_subprocess``), never in-process. The
    Arrow/LanceDB native layer can SIGSEGV inside ``create_table`` on the pipeline's torch+pyarrow
    process (mimalloc ``mi_thread_init`` on a LanceDB background-loop thread with pthread state left
    dirty by torch), and a native signal is uncatchable — an in-process ``index_corpus`` call takes
    the WHOLE pipeline run down (#1205, and its resurfacing here on the single-feed path). The
    multi-feed finalize (``corpus_operations``) already isolates this way; this closes the
    single-feed gap so a native index crash is a non-fatal subprocess exit, not a killed run.
    """
    if getattr(cfg, "skip_auto_vector_index", False) is True:
        return False
    if getattr(cfg, "vector_search", False) is not True:
        return False
    from .reindex import run_index_in_subprocess

    return bool(
        run_index_in_subprocess(
            output_dir, cfg, backbone_changed_relpaths=backbone_changed_relpaths
        )
    )
