"""Scraping stage for RSS feed fetching and parsing.

This module handles RSS feed fetching, parsing, and episode preparation.
"""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, TYPE_CHECKING

from ... import config, config_constants, models

if TYPE_CHECKING:
    from ...models import Episode, RssFeed
else:
    Episode = models.Episode  # type: ignore[assignment]
    RssFeed = models.RssFeed  # type: ignore[assignment]
from ...rss import (
    create_episode_from_item,
    extract_feed_category,
    extract_feed_metadata,
    extract_item_guid,
    published_date_for_episode_filter,
)

# Module scope is safe here — verified under five import orders (scraping-first, package-first,
# corpus_scope-first, cli entrypoint, indexer-first). An earlier version of this import sat
# inline under a comment claiming a cycle through ``workflow.metadata_generation``; that claim
# was wrong and is recorded here so nobody re-inlines it on the strength of it.
from ...search.corpus_scope import (
    dedupe_metadata_paths_newest_run_per_episode,
    run_recency_epoch,
)
from ...utils import audio_fingerprint, filesystem
from ...utils.utc import rfc2822_from_iso
from ..types import FeedMetadata

logger = logging.getLogger(__name__)


def fetch_and_parse_feed(cfg: config.Config) -> tuple[RssFeed, bytes]:  # type: ignore[valid-type]
    """Fetch and parse RSS feed.

    Fetches RSS feed once and returns both the parsed feed and raw XML bytes
    to avoid duplicate network requests.

    Args:
        cfg: Configuration object

    Returns:
        Tuple of (Parsed RssFeed object, RSS XML bytes)
    """
    from ...rss import downloader, feed_cache, parse_rss_items

    if cfg.rss_url is None:
        raise ValueError("RSS URL is required")

    # Optional disk cache (e.g. acceptance session sets PODCAST_SCRAPER_RSS_CACHE_DIR)
    cached_rss = feed_cache.read_cached_rss(cfg.rss_url)
    if cached_rss is not None:
        rss_bytes = cached_rss
        feed_base_url = cfg.rss_url
    else:
        resp = downloader.fetch_rss_feed_url(cfg.rss_url, cfg.user_agent, cfg.timeout, stream=False)
        if resp is None:
            raise ValueError("Failed to fetch RSS feed.")

        try:
            rss_bytes = resp.content
            # httpx.Response.url is an httpx.URL object; downstream ``urljoin``
            # expects a plain str.
            feed_base_url = str(resp.url) if resp.url else cfg.rss_url
        finally:
            resp.close()

    # Parse RSS feed
    try:
        feed_title, feed_authors, items = parse_rss_items(rss_bytes)
    except Exception as exc:
        raise ValueError(f"Failed to parse RSS XML: {exc}") from exc

    if cached_rss is None:
        feed_cache.write_cached_rss(cfg.rss_url, rss_bytes)

    # Populate the channel-level description. parse_rss_items only returns title/authors/items, so
    # without this feed.description is None on the pipeline path and every description-driven step —
    # host statement/NER (detect_hosts_from_feed) above all — runs blind. The RssFeed.description
    # field is documented and read downstream; it was simply never wired here (smell-audit F6).
    # `language` is wired here for exactly the reason `description` above it was (smell-audit
    # F6): `fetch_and_parse_rss` parses the channel tag, but the PIPELINE does not call that
    # function — it builds its own RssFeed here, and the field was simply never passed.
    #
    # The cost was Phase 0's entire headline. Measured before this line existed: a feed
    # declaring `es-ES` produced `transcription_language(cfg) == "en"` while the metadata writer
    # recorded `es / rss` — two answers to one question — and a `de`-tagged feed produced NO
    # skip reason at all, so it would have been transcribed as English by a chain that can fall
    # back to `base`. Every new episode also recorded `language_source: profile_default`, which
    # is the "measured the configuration, not the corpus" signature the arc §3.1 warns about.
    from ...rss.licence import channel_licence_from_bytes
    from ...rss.parser import _channel_description, _channel_language, _channel_podcast_ns

    feed = RssFeed(
        title=feed_title,
        authors=feed_authors,
        items=items,
        base_url=feed_base_url,
        description=_channel_description(rss_bytes),
        language=_channel_language(rss_bytes),
        # #2325: what the publisher declares about licence and copyright, as evidence.
        licence=channel_licence_from_bytes(rss_bytes, feed_base_url, cfg.rss_url),
        podcast_ns=_channel_podcast_ns(rss_bytes),
    )
    logger.debug("Fetched RSS feed title=%s (%s items)", feed.title, len(feed.items))

    return feed, rss_bytes


def extract_feed_metadata_for_generation(
    cfg: config.Config, feed: RssFeed, rss_bytes: bytes  # type: ignore[valid-type]
) -> FeedMetadata:
    """Extract feed metadata for metadata generation.

    Args:
        cfg: Configuration object
        feed: Parsed RssFeed object
        rss_bytes: Raw RSS XML bytes (reused from initial fetch to avoid duplicate request)

    Returns:
        FeedMetadata tuple
    """
    if not cfg.generate_metadata or not rss_bytes:
        return FeedMetadata(None, None, None)

    try:
        feed_description, feed_image_url, feed_last_updated = extract_feed_metadata(
            rss_bytes, feed.base_url
        )
        feed_category = extract_feed_category(rss_bytes)
        return FeedMetadata(feed_description, feed_image_url, feed_last_updated, feed_category)
    except Exception as exc:
        logger.debug("Failed to extract feed metadata: %s", exc)
        return FeedMetadata(None, None, None)


def collect_existing_guids(output_dir: str) -> Set[str]:
    """Collect the GUIDs of episodes already persisted under ``output_dir``.

    Scans ``output_dir/run_*/metadata/*.metadata.json`` (the per-feed corpus
    layout — ``cfg.output_dir`` is already the feed leaf during selection) and
    reads each ``episode.guid``. Used by the #876 existing-only migration mode to
    restrict the episode set to data already on disk. Dedupes the cross-run
    duplicate dirs into a set; corrupt or guid-less files are skipped, not fatal.
    """
    root = Path(output_dir)
    # Per-feed leaf layout, plus a defensive fallback for a flat single-run dir.
    patterns = ("run_*/metadata/*.metadata.json", "metadata/*.metadata.json")
    guids: Set[str] = set()
    scanned = 0
    for pattern in patterns:
        for meta_path in root.glob(pattern):
            scanned += 1
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.debug("Skipping unreadable metadata %s: %s", meta_path, exc)
                continue
            guid = (data.get("episode") or {}).get("guid")
            if isinstance(guid, str) and guid.strip():
                guids.add(guid.strip())
    logger.info(
        "Existing-only (#876): scanned %s on-disk metadata file(s) under %s; "
        "%s distinct GUID(s)",
        scanned,
        output_dir,
        len(guids),
    )
    return guids


def _drop_already_ingested(items: List[Any], cfg: config.Config) -> List[Any]:
    """Remove feed items whose guid is already on disk (``episode_selection=unprocessed``).

    THE DRIFT THIS FIXES. ``episode_offset`` counts POSITIONS in the feed as it stands right
    now, and positions move as a feed publishes. "Give me the next 10 I do not have" expressed
    as "skip the newest 10" is only equivalent while the feed is frozen. Measured on the
    2026-08-31 batch: feeds finished at 8, 8, 8, 8, 7, 7, 7 of a requested 10, because each had
    published 2-3 episodes since the previous run, so ``offset=10`` landed 2-3 items shallower
    than intended and re-selected episodes already ingested.

    Nothing was corrupted — ``skip_existing`` dropped the overlap correctly, which is the safety
    net working. But the drop happens AFTER ``max_episodes`` has already been spent on those
    items, so the limit is consumed by work that will not happen. The shortfall grows with the
    gap between runs.

    Filtering by GUID before the limit makes "10" mean ten episodes of actual work, and is
    immune to feed movement — the same principle ``corpus_metadata_index`` applies elsewhere:
    resolve by stable identity, never by position.

    Deliberately NOT the default, and deliberately not a change to ``episode_offset``: that flag
    is documented positional behaviour (#521, RSS_GUIDE, CONFIGURATION, and an E2E suite), and
    silently redefining it would break callers who want a genuine positional window.
    """
    out_dir = getattr(cfg, "output_dir", None)
    if not out_dir:
        # No output dir means nothing is on disk to compare against. Keep every item rather
        # than filtering against an empty set by accident.
        logger.warning(
            "episode_selection=unprocessed: no output_dir on the config; cannot tell what is "
            "already ingested, so NOTHING is filtered and --max-episodes still counts "
            "positions."
        )
        return items
    known = collect_existing_guids(str(out_dir))
    # A content-duplicate skip (#1656) writes no metadata; without this its republish is
    # offered as new work every run.
    known |= audio_fingerprint.known_duplicate_identities(
        audio_fingerprint.resolve_index_root(cfg, None),
        feed_url=str(getattr(cfg, "rss_url", None) or "") or None,
    )
    if not known:
        logger.info(
            "episode_selection=unprocessed: no episodes on disk under %s; nothing to filter "
            "(every feed item is a candidate).",
            cfg.output_dir,
        )
        return items

    kept: List[Any] = []
    dropped = 0
    unidentified = 0
    for it in items:
        guid = extract_item_guid(it)
        if not guid:
            # An item we cannot identify must stay a candidate: dropping it would silently
            # shrink the reachable feed, and skip_existing still guards the duplicate case.
            unidentified += 1
            kept.append(it)
            continue
        if str(guid).strip() in known:
            dropped += 1
            continue
        kept.append(it)

    logger.info(
        "episode_selection=unprocessed: %d feed item(s) already ingested and dropped BEFORE the "
        "limit; %d candidate(s) remain%s. This is what makes --max-episodes mean 'N episodes of "
        "work' rather than 'N positions in a feed that moves'.",
        dropped,
        len(kept),
        f" ({unidentified} item(s) had no guid and were kept)" if unidentified else "",
    )
    return kept


_ITUNES_NS = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"


def _episode_title(item: Any) -> str:
    try:
        el = item.find("title")
        return (el.text or "").strip() if el is not None else "(untitled)"
    except Exception:  # noqa: BLE001 - a filter must not take the run down
        return "(untitled)"


def _episode_duration_seconds(item: Any) -> "int | None":
    """Seconds from ``itunes:duration``; None when absent or unparsable.

    Accepts the three shapes feeds actually use: bare seconds, ``MM:SS``, and ``HH:MM:SS``.
    """
    try:
        el = item.find(f"{_ITUNES_NS}duration")
        raw = (el.text or "").strip() if el is not None else ""
    except Exception:  # noqa: BLE001
        return None
    if not raw:
        return None
    try:
        if ":" not in raw:
            return int(float(raw))
        parts = [int(float(p)) for p in raw.split(":")]
    except (TypeError, ValueError):
        return None
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return None


def _drop_unprocessably_long(items: List[Any], cfg: config.Config) -> List[Any]:
    """Drop episodes longer than the extractor's context window can hold (#1975).

    Such an episode does not fail — it TRUNCATES, and quote extraction never sees its tail. It
    still emits insights, still scores against the §5i gates, and still looks fine. That is worse
    than not having the episode at all: a gap is measurable and can be backfilled the day
    chunk/map-reduce lands, whereas silently degraded data pollutes the corpus and the gates that
    decide which feeds to onboard.

    Filtered HERE, before ``max_episodes``, so a rejected episode does not consume the budget and
    a processable one takes its place — the same reasoning as the note on ``_drop_already_ingested``
    above.

    The ceiling is DERIVED from the window this deployment serves — it is exactly what the
    extractor can read, never a chosen number. It disappears when chunking removes the limitation.
    """
    # #2050: there is no fallback ceiling, and that is deliberate.
    #
    # This gate runs at scrape time, before any provider is resolved, so it cannot ask a server.
    # It reads what the registry materialized for the profile (`llm_served_context_tokens`), which
    # comes from the summary StageOption — a provider/model/endpoint triple, i.e. a deployment,
    # which is what a context window is a property of.
    #
    # If NOTHING declared a window we do not know it, and we must not invent one. Skipping an
    # episode is a permanent editorial decision; making it on a guessed number is how one DGX
    # container's --max-model-len became the episode-length policy for every provider in the
    # fleet, including the 1M-token ones. So: no declaration, no skip. An episode that turns out
    # not to fit gets a 400 naming the real limit, and the provider clamps and retries.
    #
    # This is also what makes #1985 a config change: raise the served window and the ceiling moves
    # with it, instead of long episodes being admitted by one number and truncated by six others.
    ceiling = int(getattr(cfg, "max_episode_seconds", 0) or 0)
    budget_chars = None
    if not ceiling:
        budget_chars = config_constants.scrape_gate_budget_chars(
            int(getattr(cfg, "llm_served_context_tokens", 0) or 0),
            response_tokens=config_constants.GI_QUOTE_RESPONSE_TOKENS,
        )
        if budget_chars is None:
            return list(items)
        ceiling = int((budget_chars / config_constants.CHARS_PER_MINUTE_OF_SPEECH) * 60)
    kept: List[Any] = []
    skipped: List[Tuple[str, int]] = []
    for item in items:
        seconds = _episode_duration_seconds(item)
        # Unknown duration is NOT a reason to skip — many feeds omit itunes:duration, and
        # refusing them would silently shrink the corpus for a metadata gap.
        if seconds is not None and seconds > ceiling:
            skipped.append((_episode_title(item), seconds))
            continue
        kept.append(item)

    if skipped:
        logger.warning(
            "Skipping %d episode(s) longer than the %d-minute processing ceiling (#1975). These "
            "are NOT truncated-and-kept: quote extraction cannot see past %s, and a silently "
            "partial episode is worse than a missing one. Raising the served context window "
            "(#1985) or chunk/map-reduce (#1984) removes this limit. Skipped: %s",
            len(skipped),
            ceiling // 60,
            f"{budget_chars:,} chars" if budget_chars else "the configured ceiling",
            "; ".join(f"{title[:52]} ({secs // 60}min)" for title, secs in skipped[:5]),
        )
    return kept


def _on_disk_guid_index(output_dir: str) -> Dict[str, Tuple[int, Dict[str, Any], Path]]:
    """``{guid: (on_disk_idx, episode_metadata, metadata_path)}`` for the corpus under
    ``output_dir``.

    The ``idx`` is read from the ``NNNN - Title.metadata.json`` filename prefix — the same number
    the transcript files carry — so a reprocess assigns each episode the idx its on-disk transcript
    is stored under. Assigning idx by feed-enumerate position (as the normal ingest path does) only
    aligned by luck when the newest feed items happened to be files 0001..N; aged-out episodes need
    their true on-disk idx or ``relabel_only``/``rediarize_only`` cannot find them.

    THE PATH IS RETURNED BECAUSE THE IDX IS NOT AN IDENTIFIER. It is unique within a ``run_*``
    directory and nowhere else, and a feed accumulates run dirs — 397 of them across production.
    The reprocess stages used to re-find the transcript by globbing ``{idx} - *.txt`` across the
    whole feed root and taking newest-mtime; on a16z's 48 episodes spread over 14 runs that mapped
    every episode onto one of 15 transcripts and relabelled 33 of them onto another episode's file.
    The caller now carries this path onto the Episode so the stage opens the file this metadata
    describes rather than searching for one that looks like it.
    """
    root = Path(output_dir)
    out: Dict[str, Tuple[int, Dict[str, Any], Path]] = {}
    # The feed-nested patterns are NOT optional extras — ``feeds/<slug>/run_*/metadata/`` is the
    # layout production actually writes (every one of prod's 397 run dirs lives under it). With
    # only the flat patterns, ``reprocess_existing_only`` raised "no on-disk episode GUIDs were
    # found" against a corpus that was sitting right there, which reads as a missing corpus
    # rather than an unsupported layout. Same four patterns ``corpus_metadata_index`` scans.
    #
    # The candidates are DEDUPED to the newest run per episode before indexing, and sorted.
    # Without that, adding the feed-nested patterns would make the same guid appear in several
    # run dirs and let ``if guid in out: continue`` keep whichever ``Path.glob`` yielded first
    # — filesystem order, not even lexicographic. The ``idx`` this returns is load-bearing:
    # ``_reprocess_existing_episodes`` uses it so the relabel_only / rediarize_only transcript
    # glob matches, so a non-deterministic idx silently targets a SUPERSEDED run's transcript.
    # Same central membership rule ``corpus_metadata_index`` uses, for the same reason.
    candidates: List[Path] = []
    for pattern in (
        "run_*/metadata/*.metadata.json",
        "metadata/*.metadata.json",
        "feeds/*/run_*/metadata/*.metadata.json",
        "feeds/*/metadata/*.metadata.json",
    ):
        candidates.extend(sorted(root.glob(pattern)))

    # Deliberately NOT wrapped in ``except ImportError`` (the import is at module scope above).
    # It carried one until a test of that branch showed the fallback was worse than the failure
    # it handled: with no dedupe, ``if guid in out: continue`` keeps the FIRST candidate and the
    # globs are sorted ascending, so a reprocessed episode resolved to its OLDEST run every
    # time. That idx feeds the ``{idx} - *.txt`` transcript glob, so relabel_only /
    # rediarize_only would have re-derived a superseded transcript and written it over the
    # current one — silent corruption behind a WARNING and a zero exit.
    candidates = dedupe_metadata_paths_newest_run_per_episode(root, candidates)

    for meta_path in candidates:
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        episode = data.get("episode", {}) if isinstance(data, dict) else {}
        guid = episode.get("guid")
        if not guid or guid in out:
            continue
        # Leading digits of the filename are the episode idx: "0003 - Title.metadata.json" -> 3.
        digits = ""
        for ch in meta_path.name:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            continue
        out[str(guid)] = (int(digits), episode, meta_path)
    return out


def _synthesize_feed_item(guid: str, episode_meta: Dict[str, Any]) -> ET.Element:
    """An RSS ``<item>`` reconstructed from on-disk metadata for an aged-out episode.

    Carries guid, title, pubDate to identify + place the episode, AND the ``description`` (+
    ``link``) from the stored episode block. The description is load-bearing: speaker detection
    reads the episode title+description to extract guest names (``_detect_speakers_for_episode`` ->
    ``extract_episode_description``), so a synthesized item WITHOUT it silently guts metadata-driven
    guest naming for every reconstructed episode on a reprocess — while live-served episodes in the
    same run keep it. It has NO enclosure, so ``media_url`` resolves to ``None`` — fine for
    ``relabel_only`` (reads the on-disk transcript), while ``rediarize_only`` resolves audio from
    the cache by guid. (Storing the enclosure URL at ingest is the forward-looking re-download fix.)
    """
    item = ET.Element("item")
    ET.SubElement(item, "guid").text = str(guid)
    ET.SubElement(item, "title").text = str(episode_meta.get("title") or "")
    published = episode_meta.get("published_date")
    if published:
        # RFC 2822, which rss.parser reads; the stored ISO string it cannot, so the episode lost
        # its publish date on every reprocess. A naive stored value comes back as -0000, as sent.
        try:
            ET.SubElement(item, "pubDate").text = rfc2822_from_iso(str(published))
        except ValueError:
            logger.warning("guid %s: stored published_date %r is not ISO 8601", guid, published)
    description = episode_meta.get("description")
    if description:
        ET.SubElement(item, "description").text = str(description)
    link = episode_meta.get("link")
    if link:
        ET.SubElement(item, "link").text = str(link)
    # DURATION. Carried so a reconstructed episode is PRICEABLE. The pre-flight cost gate values
    # a selection from each episode's audio duration; without this an aged-out episode reads as
    # unknown-duration and the gate can only guess at it. The parser reads
    # <itunes:duration> (rss/parser.py:491) and accepts a bare seconds string, which is exactly
    # what the stored metadata holds.
    duration_seconds = episode_meta.get("duration_seconds")
    if duration_seconds is not None:
        try:
            ET.SubElement(item, "{http://www.itunes.com/dtds/podcast-1.0.dtd}duration").text = str(
                int(float(duration_seconds))
            )
        except (TypeError, ValueError):
            pass
    return item


def _transcript_beside_metadata(meta_path: Path) -> Optional[str]:
    """The transcript belonging to THIS metadata file, or ``None`` if it is not on disk.

    Two ways to name it and they must agree. The ``<run>/transcripts/<stem>.txt`` sibling is named
    by THIS metadata file; the stored ``content.transcript_file_path`` is what the run recorded.

    THE STORED POINTER IS NOT TRUSTED ON ITS OWN, and that is #2082. On 147 of 2,297 production
    records it names ANOTHER episode's transcript — and that file exists, with its
    ``.segments.json`` beside it, which is exactly what makes the audit call it a confirmed
    misattribution. This function used to try the pointer FIRST, so a scoped ``relabel_only`` of
    episode A resolved to B's transcript, overwrote B's text with names re-resolved from B's words,
    and rewrote B's roster (``_rewrite_speaker_record_in_place`` derives the record from the
    transcript's stem). The repair step re-inflicted the damage it was run to fix, and left A
    untouched.

    So: the sibling wins, and the pointer is accepted only when it names the same episode. Equality
    is the wrong test for that — the metadata filename truncates the title and the transcript
    filename does not, which is why :func:`~podcast_scraper.utils.filesystem.names_the_same_episode`
    is shared with the audit rather than re-derived here (280 of 2,298 records differ by truncation
    alone).

    Returning ``None`` is a REFUSAL, and refusing is the point: the caller skips the episode and
    says so, where falling through to another episode's transcript is silent corruption.

    A ``.segments.json`` sibling is required, because a transcript with no per-segment diarization
    is nothing the relabel stage can work on — returning it would only move the failure later, and
    make it look like a naming failure rather than a missing input.
    """
    run_dir = meta_path.parent.parent
    stem = meta_path.name[: -len(".metadata.json")]
    candidates = [run_dir / filesystem.TRANSCRIPTS_SUBDIR / f"{stem}.txt"]
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        rel = str(((data or {}).get("content") or {}).get("transcript_file_path") or "").strip()
    except (OSError, json.JSONDecodeError):
        rel = ""
    if rel:
        pointed = run_dir / rel
        pointed_stem = pointed.name[: -len(".txt")] if pointed.name.endswith(".txt") else ""
        if pointed_stem and filesystem.names_the_same_episode(stem, pointed_stem):
            candidates.append(pointed)
    for path in candidates:
        if (
            path.is_file()
            and path.with_name(path.name[: -len(".txt")] + ".segments.json").is_file()
        ):
            return str(path)
    return None


def _transcript_in_a_sibling_run(meta_path: Path, guid: str) -> Optional[str]:
    """This episode's transcript in ANOTHER run of the SAME feed, or ``None``.

    THE NEWEST RECORD IS NOT ALWAYS THE ONE WITH THE TRANSCRIPT. A reprocess writes fresh metadata
    into its new run directory while the transcript it relabelled stays where it was, so the newest
    copy of an episode can sit alone in a run whose ``transcripts/`` is empty. Nine of the ten
    episodes corrupted on 2026-09-23 were in exactly that state: their own transcript existed, two
    directories away, and the idx glob "found" a different episode's instead.

    Why this is safe where the idx glob was not — identity, not resemblance:

    * **Anchored on guid.** A candidate is eligible only when its stored ``episode.guid`` EQUALS
      this record's. Within a feed the corpus already stakes everything on guid uniqueness
      (:func:`_on_disk_guid_index` collapses by it), so this adds no exposure it does not already
      carry. No guid, or a guid shared by two records inside one candidate run, means UNKNOWN and
      is refused — ambiguity is never resolved by picking one.
    * **Feed-scoped by construction.** The search space is this record's own feed root
      (``<feed>/run_*/metadata``), never a corpus-wide walk: publishers do ship non-unique guids
      ("1", a reused URL), and a cross-feed hit would pull another podcast's transcript into a
      stage that OVERWRITES what it is given.
    * **Strictly vouched.** Each candidate is resolved through :func:`_transcript_beside_metadata`,
      which requires the exact-stem ``.txt`` AND its ``.segments.json``. Never the lax
      ``run_index._transcript_beside``, whose ``{base}.*`` fallback can hand back a
      ``.segments.json`` or a ``.cleaned.txt`` as "the transcript".
    * **Newest run first**, by :func:`run_recency_epoch` — the corpus's own supersession rule, not
      mtime and not glob order. ``_on_disk_guid_index`` records that first-glob-wins once resolved
      to the OLDEST run.

    Residual, accepted: if a newer run re-transcribed the episode and that copy is missing or
    unvouchable, an older run's copy can be used — superseded words of the SAME episode, a
    degradation, never another episode's. The caller logs which run was used.
    """
    if not guid:
        return None
    own_run = meta_path.parent.parent
    # A RECORD NOT INSIDE A `run_*` DIRECTORY HAS NO SIBLING-RUN CONCEPT, and deriving a search
    # root for one escapes the corpus. `_on_disk_guid_index` also feeds selection from the FLAT
    # layout (`<root>/metadata/*.json`, see its patterns); for such a record `parent.parent.parent`
    # is the parent of the corpus root, so `glob("run_*")` would scan directories BESIDE the output
    # dir — another corpus in single-feed layout, eligible on guid alone. Prod is entirely
    # `feeds/<slug>/run_*` (measured: 2312 of 2312 records), so this is a latent trap rather than a
    # live one, but the guard costs one line.
    if not own_run.name.startswith("run_"):
        return None
    feed_root = own_run.parent
    if not feed_root.is_dir():
        return None
    candidates: List[Tuple[float, Path]] = []
    for run_dir in feed_root.glob("run_*"):
        if run_dir == own_run or not run_dir.is_dir():
            continue
        same_guid = [
            p
            for p in run_dir.glob(f"{filesystem.METADATA_SUBDIR}/*.metadata.json")
            if _metadata_guid(p) == guid
        ]
        if len(same_guid) != 1:
            # 0 = this run does not hold the episode. >1 = two records claim one guid in a single
            # run, which is exactly the ambiguity this function exists not to guess at.
            if len(same_guid) > 1:
                logger.warning(
                    "reprocess: %s holds %d records for guid %s — skipping that run as ambiguous",
                    run_dir.name,
                    len(same_guid),
                    guid,
                )
            continue
        candidates.append((run_recency_epoch(same_guid[0], run_dir.name), same_guid[0]))

    # Tie-break on the path, mirroring `corpus_scope`'s (epoch, run_seg, path) ordering: two
    # timestamp-less `run_append_*` dirs can share an epoch, and glob order is not deterministic.
    for _recency, cand_meta in sorted(
        candidates, key=lambda kv: (kv[0], kv[1].as_posix()), reverse=True
    ):
        found = _transcript_beside_metadata(cand_meta)
        if found:
            return found
    return None


def _metadata_guid(meta_path: Path) -> str:
    """The stored ``episode.guid`` for one metadata artifact, or ``""`` when unreadable."""
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    return str(((data or {}).get("episode") or {}).get("guid") or "").strip()


def _reprocess_existing_episodes(
    feed: RssFeed,  # type: ignore[valid-type]
    feed_items: List[Any],
    cfg: config.Config,  # type: ignore[valid-type]
    total_items: int,
) -> List[Episode]:  # type: ignore[valid-type]
    """Build the reprocess episode set from the on-disk corpus, drift-immune (#876 follow-up).

    Every on-disk episode is reached: the live feed supplies items it still serves (preferred — a
    real enclosure for audio), and the rest are reconstructed from on-disk metadata. Each episode is
    given its on-disk idx so the ``relabel_only`` / ``rediarize_only`` transcript glob matches.
    """
    if cfg.output_dir is None:
        raise ValueError("reprocess_existing_only requires output_dir to locate the on-disk corpus")
    guid_index = _on_disk_guid_index(cfg.output_dir)
    if not guid_index:
        raise ValueError(
            "reprocess_existing_only is set but no on-disk episode GUIDs were found under "
            f"{cfg.output_dir}/run_*/metadata/. Wrong --output-dir, or the corpus is not present."
        )
    # The DENOMINATOR, captured before the work-list narrows guid_index below. "32 of 678" is
    # the line whose absence let a 32-episode repair select all 678 unnoticed for six hours.
    on_disk_total = len(guid_index)
    feed_by_guid: Dict[str, Any] = {}
    for it in feed_items:
        g = extract_item_guid(it)
        if g in guid_index and g not in feed_by_guid:
            feed_by_guid[g] = it

    # A WORK-LIST RESTRICTS THE RUN. It does not merely nominate episodes within it.
    #
    # 2026-08-19 incident. `--reprocess-episode-ids <32 episodes>` re-transcribed ~181 episodes
    # across healthy feeds, downloaded 15 GB of fresh media, drained the operator's Deepgram
    # balance to zero, and never reached the 32 it was asked to repair. Cost: ~$50 and six hours,
    # for nothing.
    #
    # Every part behaved as written. `reprocess_episode_ids` implies `reprocess_existing_only`,
    # which correctly stops NEW episodes being fetched — and then makes the episode set the WHOLE
    # on-disk corpus. The work-list's only other job was to force its members past
    # `skip_existing`... which defaults to False, is unset in cloud_balanced, and is not passed by
    # reprocess-prod.yml. Nothing was being skipped, so "force past the skip" selected everything.
    # The one guard that mentions this (`_warn_reprocess_existing_only_without_source`) warns that
    # matched episodes "would simply be skipped under skip_existing" — describing a world where
    # that flag is on.
    #
    # Naming 32 episodes can only ever mean "these 32". Restricting here makes that true
    # regardless of skip_existing, the profile, or which flags the caller remembered.
    wanted_ids = set(getattr(cfg, "reprocess_episode_ids", None) or ())
    if wanted_ids:
        # Register the ask ONCE per process, and this feed's hits, so the end of the batch can
        # report against the denominator. No single feed can do that: a 32-episode list drawn
        # from two feeds matches nothing in the other twelve, which is normal.
        from ..worklist_report import get_worklist_report

        _report = get_worklist_report()
        _report.request(wanted_ids)
        _report.mark_feed_searched()

        kept = {
            guid: entry
            for guid, entry in guid_index.items()
            if guid in wanted_ids or str(entry[1].get("episode_id") or "") in wanted_ids
        }
        _report.mark_matched(
            [g for g in kept] + [str(e[1].get("episode_id") or "") for e in kept.values()]
        )
        # NO MATCHES IN *THIS FEED* IS NORMAL AND MUST NOT FAIL THE RUN.
        #
        # Prod is multi-feed: cli.py loops feed_targets and builds a per-feed config with its own
        # output_dir (feeds/<slug>), while every feed's config carries the WHOLE work-list. A
        # 32-episode list drawn from one feed therefore matches nothing in the other 13 — the
        # normal case, not an error. Raising here would be classified "hard"
        # (corpus_operations.py:176-179 — a ValueError not naming an RSS fetch/parse failure) and
        # would exit the batch red with ~11 incidents logged against healthy feeds, even when all
        # 32 targets repaired perfectly. The first version of this guard did exactly that; it was
        # tested only against a single-feed corpus, which is not the topology prod runs.
        #
        # Returning an empty set keeps the safety property that matters — a work-list run NEVER
        # falls back to the whole corpus — while letting the other feeds proceed.
        if not kept:
            logger.info(
                "reprocess work-list: none of the %d listed episode(s) are in this feed's corpus "
                "(%s) — nothing to do here; other feeds are unaffected",
                len(wanted_ids),
                cfg.output_dir,
            )
            return []
        logger.info(
            "reprocess work-list: restricting this run to %d of %d on-disk episodes in %s",
            len(kept),
            len(guid_index),
            cfg.output_dir,
        )
        guid_index = kept

    episodes: List[Episode] = []  # type: ignore[valid-type]
    reconstructed = 0
    # THE ON-DISK IDX IS NOT UNIQUE AND `idx` MUST BE. It is read from the filename prefix, and
    # every run directory numbers its episodes from 0001 — so a16z's fourteen run dirs give
    # fourteen "episode 1"s, and a 48-episode selection there carries only ~15 distinct values with
    # up to five episodes sharing one. The pipeline keys per-episode state and output filenames on
    # `idx`, so those five collided: metadata was written for one episode carrying another's
    # transcript path, and 41 of 48 artifacts never landed at all.
    #
    # It was the on-disk idx only so the `{idx} - *.txt` transcript search could find the file.
    # That reason is gone — each episode now carries `on_disk_transcript` resolved from its own
    # metadata record — so the number is free to be what it has to be: unique within this run. The
    # original is preserved on the Episode for the legacy search, which is now a warned-about
    # fallback rather than the mechanism.
    for seq, (guid, (idx, episode_meta, meta_path)) in enumerate(
        sorted(guid_index.items(), key=lambda kv: kv[1][0]), start=1
    ):
        item = feed_by_guid.get(guid)
        if item is None:
            item = _synthesize_feed_item(guid, episode_meta)
            reconstructed += 1
        episode = create_episode_from_item(item, seq, feed.base_url)
        episode.on_disk_idx = idx
        # The stored transcript URLs, so `retranscript_only` can re-fetch. A synthesized feed item
        # carries none of its own, and for an aged-out episode the live feed may no longer offer it.
        try:
            _stored = json.loads(meta_path.read_text(encoding="utf-8"))
            _urls = ((_stored or {}).get("content") or {}).get("transcript_urls") or []
            episode.on_disk_transcript_urls = [u for u in _urls if isinstance(u, dict)] or None
        except (OSError, json.JSONDecodeError):
            episode.on_disk_transcript_urls = None
        episode.on_disk_transcript = _transcript_beside_metadata(meta_path)
        _from_sibling_run = None
        if not episode.on_disk_transcript:
            # The own-run record refused. Before giving up, look for THIS episode (by guid, inside
            # THIS feed) in another run — see `_transcript_in_a_sibling_run` for why that is
            # identity-safe where the idx glob was not. Resolving here, at selection, keeps
            # `_existing_transcript_for` a pure lookup and preserves the invariant that nothing
            # searches downstream of a refusal.
            _from_sibling_run = _transcript_in_a_sibling_run(meta_path, guid)
            episode.on_disk_transcript = _from_sibling_run
        # SAY WHICH FILE THIS EPISODE IS ABOUT, at the moment it is decided. A reprocess OVERWRITES
        # the transcript it picks, and when a run came back with six of seven episodes relabelled
        # onto another episode's transcript there was no way to tell from the logs whether the
        # resolution was wrong or the fallback had silently fired — the components all behaved
        # correctly when tested in isolation afterwards. One line per episode settles it.
        if episode.on_disk_transcript and _from_sibling_run:
            # ADOPTION MUST BE VISIBLE. The stem is identical across runs, so printing the filename
            # alone cannot distinguish "resolved from its own record" from "adopted another run's
            # copy" — and on a repair run this line IS the audit trail. Name the run.
            _resolution = (
                f"{Path(episode.on_disk_transcript).name} "
                f"[ADOPTED from {Path(_from_sibling_run).parent.parent.name}: "
                f"its own run held no vouchable transcript]"
            )
        elif episode.on_disk_transcript:
            _resolution = Path(episode.on_disk_transcript).name
        elif cfg.pipeline_stage in config.STAGES_REUSING_ON_DISK_ARTIFACTS:
            # Only these stages NEED an existing transcript, so only for them is "no transcript"
            # a skip. `_existing_transcript_for` refuses rather than falling back to the idx
            # search, and this is the one line per episode an operator reads, so it must not
            # advertise behaviour that was removed.
            _resolution = "NO OWN TRANSCRIPT and none in a sibling run — SKIPPED, not guessed at"
        elif getattr(cfg, "transcribe_missing", False):
            # A run that WILL transcribe does not need an existing transcript — it is about to
            # create one. Printing "SKIPPED" here was wrong, observed 2026-09-24: the repair
            # probe logged SKIPPED for "What's Going On With Lettuce?" and then downloaded
            # media, ran ASR and wrote a correct transcript.
            _resolution = "no transcript on disk — will be transcribed by this run"
        else:
            # ...but do NOT promise a transcription the config has disabled. `rederive_only`
            # coerces `transcribe_missing=false` (config.py:4905), so the first version of this
            # branch promised ASR for exactly the stage that cannot do it — the same
            # says-the-opposite-of-what-happens defect it replaced, one branch over.
            _resolution = (
                "no transcript on disk and this run does not transcribe "
                "(transcribe_missing=false) — nothing to work on"
            )
        logger.info(
            "reprocess: [%s] (on-disk %s) %r -> %s",
            seq,
            idx,
            str(episode_meta.get("title") or "")[:60],
            _resolution,
        )
        episodes.append(episode)

    logger.info(
        "reprocess existing-only: %d on-disk episodes reached (%d served live by the %d-item feed, "
        "%d reconstructed from on-disk metadata after ageing out of the feed window)",
        len(episodes),
        len(episodes) - reconstructed,
        total_items,
        reconstructed,
    )
    # PRICE IT BEFORE SPENDING IT. This is the last point at which the run has cost nothing;
    # everything after it downloads media and calls a paid transcriber. Raising here is safe —
    # selection is on the main thread, before any worker exists.
    from ..selection_gate import enforce_selection_budget

    enforce_selection_budget(
        episodes, cfg, available=on_disk_total, scope=str(cfg.output_dir or "")
    )
    return episodes


class FilesModeReprocess(ValueError):
    """A reprocess of episodes with no metadata record on disk while the corpus is served from
    rows (database's review R11 (b)). A ``ValueError``, so a multi-feed run classifies it "hard"
    and exits non-zero."""


def _feed_served_episode_ids(cfg: config.Config) -> List[str]:
    """This run's feed's served episode ids in rows."""
    from ...db import intents
    from ...db.engines import corpus_ro_engine, read_connection
    from ...db.viewer import Viewer
    from ..metadata_generation import generate_feed_id

    with read_connection(corpus_ro_engine()) as conn:
        return intents.feed_served_episode_ids(
            conn, generate_feed_id(str(cfg.rss_url)), viewer=Viewer.ADMIN
        )


#: How many missing episode ids a refusal names; the count is always given.
_NAMED = 10


def reprocess_reads_rows(stage: Optional[str]) -> bool:
    """Whether a run of ``stage`` is a reprocess that must find its records on disk while the
    corpus is served from rows (:func:`refuse_files_mode_reprocess_on_rows`)."""
    from ...db.settings import corpus_served_from_rows

    return stage in config.STAGES_REUSING_ON_DISK_ARTIFACTS and corpus_served_from_rows()


def refuse_files_mode_reprocess_on_rows_for_feeds(cfgs: Iterable[config.Config]) -> None:
    """A batch's feeds, each checked as :func:`refuse_files_mode_reprocess_on_rows`, before the
    batch takes its corpus lock: one refusal naming every refused feed, so a refused batch writes
    nothing and fetches no feed."""
    refused: List[str] = []
    for cfg in cfgs:
        try:
            refuse_files_mode_reprocess_on_rows(cfg)
        except FilesModeReprocess as exc:
            refused.append(str(exc))
    if refused:
        raise FilesModeReprocess(" | ".join(refused))


def refuse_files_mode_reprocess_on_rows(cfg: config.Config) -> None:
    """Every reprocess stage (``config.STAGES_REUSING_ON_DISK_ARTIFACTS``) works from the
    episode's files on disk. Served from rows the corpus dir can lack them, and the run then
    recorded each episode unresolved (episodes from the feed) or skipped the ones with no record
    without a word (``reprocess_existing_only``). So on rows a reprocess of this feed's served
    episodes (the work-list's, when there is one) that are not all on disk is refused, naming
    them. It needs only the feed URL, the work-list and the records on disk, so the single-feed
    entries (``cli``, ``service.run``) call it before the corpus lock and ``run_pipeline`` before
    the run dir and the RSS fetch: a refused reprocess writes nothing and needs no network.
    Files mode is unchanged."""
    stage = getattr(cfg, "pipeline_stage", None)
    if not reprocess_reads_rows(stage):
        return
    targets = _feed_served_episode_ids(cfg)
    wanted = set(getattr(cfg, "reprocess_episode_ids", None) or ())
    if wanted:
        targets = [t for t in targets if t in wanted]
    on_disk = (
        {str(e[1].get("episode_id") or "") for e in _on_disk_guid_index(cfg.output_dir).values()}
        if cfg.output_dir
        else set()
    )
    missing = [t for t in targets if t not in on_disk]
    if missing:
        shown = ", ".join(missing[:_NAMED]) + (" …" if len(missing) > _NAMED else "")
        raise FilesModeReprocess(
            f"{stage} is files-mode only: the corpus is served from rows and {len(missing)} of "
            f"{len(targets)} episode(s) of {cfg.rss_url} have no metadata record under "
            f"{cfg.output_dir}: {shown}. Nothing was reprocessed."
        )


def prepare_episodes_from_feed(
    feed: RssFeed, cfg: config.Config  # type: ignore[valid-type]
) -> List[Episode]:  # type: ignore[valid-type]
    """Create Episode objects from RSS items.

    Args:
        feed: Parsed RssFeed object
        cfg: Configuration object

    Returns:
        List of Episode objects
    """
    items = list(feed.items)
    total_items = len(items)

    if cfg.episode_order == "oldest":
        items = list(reversed(items))

    if cfg.reprocess_existing_only:
        # #876 migration mode: the episode set is the WHOLE on-disk corpus, driven by on-disk
        # METADATA rather than the live-feed intersection. Feeds drift — episodes scroll out of the
        # feed's fetch window — so intersecting the live feed silently shrinks the reachable corpus
        # over time (only ~40 of 91 were reachable once). Reconstructing the aged-out episodes from
        # their on-disk metadata keeps a reprocess reaching every episode we have.
        return _reprocess_existing_episodes(feed, items, cfg, total_items)
    else:
        if cfg.episode_since is not None or cfg.episode_until is not None:
            kept: List[Any] = []
            missing_pub = 0
            for it in items:
                pub_d = published_date_for_episode_filter(it)
                if pub_d is None:
                    missing_pub += 1
                    kept.append(it)
                    continue
                if cfg.episode_since is not None and pub_d < cfg.episode_since:
                    continue
                if cfg.episode_until is not None and pub_d > cfg.episode_until:
                    continue
                kept.append(it)
            if missing_pub:
                logger.warning(
                    "Episode date filter: %s item(s) had no parseable pubDate; "
                    "keeping them in the selection (GitHub #521)",
                    missing_pub,
                )
            items = kept

        if str(getattr(cfg, "episode_selection", "position") or "position") == "unprocessed":
            items = _drop_already_ingested(items, cfg)

        items = _drop_unprocessably_long(items, cfg)

        if cfg.episode_offset:
            items = items[cfg.episode_offset :]

        if cfg.max_episodes is not None:
            items = items[: cfg.max_episodes]

    logger.info(
        "Episodes to process: %s of %s (after order/date filter/%soffset/limit)",
        len(items),
        total_items,
        "unprocessed-filter/" if getattr(cfg, "episode_selection", None) == "unprocessed" else "",
    )

    episodes = [
        create_episode_from_item(item, idx, feed.base_url)
        for idx, item in enumerate(items, start=1)
    ]
    logger.debug("Materialized %s episode objects", len(episodes))
    from ..selection_gate import enforce_selection_budget

    enforce_selection_budget(episodes, cfg, available=total_items, scope=str(cfg.output_dir or ""))
    return episodes
