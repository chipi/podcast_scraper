"""Pydantic models for viewer API responses."""

from __future__ import annotations

from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from podcast_scraper.rss.licence import LicenceDeclaration, LicenceRecord
from podcast_scraper.server.audience_filter import AUDIENCE_FIELD_DESCRIPTION


class TranscriptSegment(BaseModel):
    """One transcript segment in the player ``segments.json`` contract."""

    id: str = Field(description="Stable segment id within the episode.")
    start: float = Field(ge=0, description="Segment start time in seconds.")
    end: float = Field(ge=0, description="Segment end time in seconds.")
    text: str = Field(description="Segment transcript text.")
    speaker: str | None = Field(
        default=None,
        description="Speaker to show, in English: a person's name, or a label for a voice that is "
        "not a named person ('Host', 'Clip', 'Advertisement', 'Unidentified speaker N'). "
        "Never a raw diarization label. Clients that localise use speaker_kind / speaker_index.",
    )
    speaker_kind: str | None = Field(
        default=None,
        description="What the speaker is: 'person' (speaker is their name), 'host' (an unnamed "
        "host), 'brief' (a short cameo), 'advertisement', 'unidentified' (an unnamed voice, "
        "numbered by speaker_index), or 'role' (a role word such as 'Guest' shown as is). None "
        "when the segment has no speaker at all.",
    )
    speaker_index: int | None = Field(
        default=None,
        description="For speaker_kind 'unidentified': 1, 2, ... by first appearance in the "
        "episode, so a reader can tell two unnamed voices apart. Computed when served; not an id.",
    )


class SegmentsResponse(BaseModel):
    """Response for GET /api/app/episodes/{slug}/segments (the segments.json contract).

    The three translation fields are ADDITIVE (S2.8) — an existing client that ignores them
    sees exactly today's response, which is what lets a translated episode be served to the
    current player without a coordinated release.

    THESE ARE API SURFACE, NOT CHROME. There is no user-visible "translated from X" marker in
    v1 (D-36); a client is free to render one, but nothing in v1 does. What these fields exist
    for is that the decision is recorded and queryable rather than guessed from the text.
    """

    version: str = Field(default="1.0", description="Segments contract version.")
    episode_slug: str = Field(description="Stable episode slug this transcript belongs to.")
    segments: list[TranscriptSegment] = Field(default_factory=list)
    language: str | None = Field(
        default=None,
        description="Language of the text in `segments`, normalized (e.g. `en`, `es`). This is "
        "the language ACTUALLY SERVED, which for a translated episode is `en` by default "
        "(D-38) and the source language when `?lang=` asked for it.",
    )
    machine_translated: bool = Field(
        default=False,
        description="True when the served text came from the translation model rather than from "
        "ASR. False for a native-English episode AND for a translated episode served in its "
        "own source language — in both cases the text is what was actually spoken.",
    )
    translation_model: str | None = Field(
        default=None,
        description="The model that produced the served text, when `machine_translated`. Pinned "
        "model id including its revision where recorded (ADR-155), so a client or an audit can "
        "tell two translations of the same episode apart.",
    )
    source_language: str | None = Field(
        default=None,
        description="The episode's original language, whatever is being served. Present on a "
        "translated episode even when `language` is `en`, so a client can offer `?lang=` "
        "without a second request.",
    )


class AlternateSource(BaseModel):
    """One ``podcast:alternateEnclosure`` of an episode, as the feed states it (RFC-136)."""

    url: str = Field(description="The first source URI (origin host; bridge, never rehost).")
    mime: str | None = Field(default=None, description="The alternate's type attribute.")
    kind: Literal["audio", "video", "other"] = Field(
        description="From the type: audio/*, video/* or an HLS/DASH stream with a height is "
        "video; anything else is other."
    )
    stream: bool = Field(
        description="True for an HLS or DASH playlist (not a file: cannot be downloaded whole)."
    )
    title: str | None = Field(default=None, description="The feed's label, e.g. 'Low quality'.")
    bitrate: float | None = Field(default=None, ge=0, description="Bits per second.")
    height: int | None = Field(default=None, ge=0, description="Video height in pixels.")
    length: int | None = Field(default=None, ge=0, description="Bytes, as the feed states.")
    lang: str | None = Field(default=None, description="Language of this version.")
    default: bool = Field(default=False, description="The feed marks it the default version.")


class AudioSourceResponse(BaseModel):
    """Response for GET /api/app/episodes/{slug}/audio-source (bridge, never rehost)."""

    episode_slug: str = Field(description="Stable episode slug.")
    url: str = Field(description="Origin-host enclosure URL the client plays directly.")
    mime: str | None = Field(
        default=None, description="Enclosure MIME type when known (content.media_type)."
    )
    duration_seconds: int | None = Field(
        default=None, ge=0, description="Episode duration in seconds when known."
    )
    media_id: str | None = Field(
        default=None, description="Stable media identifier (content.media_id) when present."
    )
    strategy: Literal["direct", "proxy"] = Field(
        default="direct",
        description="'direct' = client streams the origin URL; 'proxy' (future) = "
        "no-store pass-through when a host blocks direct play.",
    )
    resolved_url: str | None = Field(
        default=None,
        description="Final URL after following redirects (only set when validate=true).",
    )
    verified: bool | None = Field(
        default=None,
        description="HEAD reachability when validate=true; null when not validated.",
    )
    content_length: int | None = Field(
        default=None, ge=0, description="Content-Length from validation when available."
    )
    alternates: list[AlternateSource] = Field(
        default_factory=list,
        description=(
            "Other versions of the episode the feed lists (``podcast:alternateEnclosure``, "
            "RFC-136): a smaller audio file, a video, another language. Empty when none."
        ),
    )
    has_video: bool = Field(
        default=False,
        description="True when the enclosure or an alternate is video (PRD-049 FR1).",
    )


class AppEpisodeDetail(BaseModel):
    """Response for GET /api/app/episodes/{slug} — consumer episode detail."""

    slug: str = Field(description="Stable episode slug.")
    audience: Optional[Literal["public", "review"]] = Field(
        default=None, description=AUDIENCE_FIELD_DESCRIPTION
    )
    licence_summary: str | None = Field(
        default=None,
        description=(
            "The licence line for this episode (#2325): its OWN declaration when it has one, else "
            "its show's as recorded when the episode was ingested. Full text: GET "
            "/api/app/episodes/{slug}/licence. Null when the feed was not checked."
        ),
    )
    licence_scope: Literal["episode", "show"] | None = Field(
        default=None,
        description="Whose declaration licence_summary is: the episode's own, or its show's.",
    )
    audio_time_map: list[tuple[float, float]] | None = Field(
        default=None,
        description=(
            "How the audio the host serves now is shifted from the transcript (#2359: hosts that "
            "insert ads at fetch time). Pairs [transcript_s, offset_s], ascending: from "
            "transcript_s on, the served audio runs offset_s seconds later. Every time this API "
            "returns is transcript time; a player converts with this map. Null: no shift known."
        ),
    )
    title: str = Field(description="Episode title.")
    feed_id: str = Field(description="Owning feed id.")
    language: str | None = Field(
        default=None,
        description=(
            "Episode language as a normalized primary subtag ('en', 'es'); null when unknown "
            "(#2176). Additive. Falls back to the feed's declared language for artifacts "
            "written before per-episode language existed."
        ),
    )
    translation_status: str | None = Field(
        default=None,
        description=(
            "How translation went for this episode (S2.8). `null` for an episode with no "
            "translation record — which is every English one and every artifact written before "
            "the stage existed. Otherwise: `translated` (a complete English artifact set is on "
            "disk and every analysis stage ran on it), `failed` (units did not translate, so "
            "summary/GI/KG were SKIPPED and only the source transcript is served — RFC-124 "
            "§5.3), `pending` (owed, not yet attempted), `skipped` (nothing to translate, or "
            "the flag was off). A client needs this to explain why a non-English episode has no "
            "insights without inferring it from their absence."
        ),
    )
    podcast_title: str | None = Field(default=None, description="Feed/show display title.")
    publish_date: str | None = Field(
        default=None, description="Publish date (YYYY-MM-DD) when known."
    )
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    duration_seconds: int | None = Field(
        default=None, ge=0, description="Episode duration when known."
    )
    episode_image_url: str | None = Field(
        default=None, description="Remote (feed-hosted) episode artwork URL — fallback only."
    )
    feed_image_url: str | None = Field(
        default=None, description="Remote (feed-hosted) feed artwork URL — fallback only."
    )
    artwork_url: str | None = Field(
        default=None,
        description="Preferred artwork: our locally-stored copy (medium size, for the player) "
        "when present. Clients use this, falling back to the remote image URLs.",
    )
    artwork_thumb_url: str | None = Field(
        default=None,
        description="The same artwork at thumb size, for any card or tile built from this "
        "detail. Never put ``artwork_url`` in a card: it is decoded at full player size.",
    )
    summary_title: str | None = Field(default=None, description="Summary title when present.")
    summary_bullets: list[str] = Field(default_factory=list, description="Summary bullet points.")
    summary_text: str | None = Field(
        default=None, description="Full summary paragraph when present."
    )
    description: str | None = Field(
        default=None,
        description="The publisher's own episode description from the feed (not our summary).",
    )
    has_transcript: bool = Field(description="Whether a transcript file is referenced.")
    has_summary: bool = Field(description="Whether any summary content is present.")
    has_gi: bool = Field(description="Whether a grounded-insight artifact exists.")
    has_kg: bool = Field(description="Whether a knowledge-graph artifact exists.")
    has_moments: bool = Field(
        default=False,
        description="Whether the episode has a moment to play: an insight the Brief shows with a "
        "timed quote. Every Moments door reads this, not ``has_gi``.",
    )
    has_bridge: bool = Field(description="Whether a canonical-identity bridge artifact exists.")


class AppEpisodeBatchResponse(BaseModel):
    """Response for GET /api/app/episodes/batch — several episode details in one request.

    For lists of saved slugs (the queue, recently played, boards, revisit): one request instead of
    one per row. Items keep the requested order; unknown slugs are listed in ``missing`` rather
    than failing the whole batch.
    """

    items: list[AppEpisodeDetail] = Field(
        default_factory=list, description="Details for the known slugs, in the requested order."
    )
    missing: list[str] = Field(
        default_factory=list, description="Requested slugs the corpus does not know."
    )


class AppEpisodeSummary(BaseModel):
    """One episode card in the consumer catalog (list-item shape).

    Lightweight by design: it carries the fields the catalog scan already produces.
    Per-artifact depth counts (insight_count, speaker_count) are intentionally NOT
    computed here (they would cost an artifact load per row) — the client reads them
    lazily from the detail / insights / entities endpoints. Artifact-presence flags
    (``has_gi`` / ``has_kg``) are the cheap depth signal for cards.
    """

    slug: str = Field(description="Stable episode slug.")
    title: str = Field(description="Episode title.")
    feed_id: str = Field(description="Owning feed id.")
    audience: Optional[Literal["public", "review"]] = Field(
        default=None, description=AUDIENCE_FIELD_DESCRIPTION
    )
    language: str | None = Field(
        default=None,
        description=(
            "Episode language as a normalized primary subtag ('en', 'es'); null when unknown "
            "(#2176). Additive. Falls back to the feed's declared language for artifacts "
            "written before per-episode language existed."
        ),
    )
    podcast_title: str | None = Field(default=None, description="Feed/show display title.")
    publish_date: str | None = Field(
        default=None, description="Publish date (YYYY-MM-DD) when known."
    )
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    duration_seconds: int | None = Field(
        default=None, ge=0, description="Episode duration when known."
    )
    episode_image_url: str | None = Field(
        default=None, description="Remote (feed-hosted) episode artwork URL — fallback only."
    )
    feed_image_url: str | None = Field(
        default=None, description="Remote (feed-hosted) feed artwork URL — fallback only."
    )
    artwork_url: str | None = Field(
        default=None,
        description="Preferred artwork: our locally-stored copy (thumb size) when present. "
        "Clients use this, falling back to the remote image URLs.",
    )
    feed_artwork_url: str | None = Field(
        default=None,
        description=(
            "The SHOW's locally-stored artwork (thumb size) — distinct from ``artwork_url``, which "
            "prefers the EPISODE's own image when it has one. A surface that groups episodes by "
            "show and wants a cover per show needs this: ``artwork_url`` would hand it whichever "
            "episode happened to come first, which is that episode's art, not the show's."
        ),
    )
    status: Literal["ready", "pending"] = Field(
        default="ready",
        description="Playability: 'ready' when a transcript exists, else 'pending'. "
        "Local-content MVP yields 'ready'; richer states arrive with scrape-on-demand (#1069).",
    )
    summary_preview: str | None = Field(
        default=None,
        description="Short, clean one-line lede for the card (summary title / first sentence) — "
        "NOT the bullets joined; the full bullets are in `summary_bullets`.",
    )
    summary_text: str | None = Field(
        default=None,
        description="The full prose summary, for the card's hover/expand preview (null if absent).",
    )
    description: str | None = Field(
        default=None,
        description="The publisher's own episode description from the feed — what an episode "
        "card shows (operator 2026-10-05: cards show the official description, not our summary).",
    )
    summary_bullets: list[str] = Field(
        default_factory=list,
        description="Summary bullet points for the card, CAPPED for size; the true count is "
        "`summary_bullet_count` (so the card stays compact while the count stays honest).",
    )
    summary_bullet_count: int = Field(
        default=0,
        ge=0,
        description="TRUE number of key points, uncapped — `summary_bullets` is a size-capped "
        "preview, so its length pins at the cap and is not the real count (BE.1).",
    )
    topics: list[str] = Field(
        default_factory=list, description="Short topic labels for card pills (from summary)."
    )
    has_transcript: bool = Field(description="Whether a transcript file is referenced.")
    has_summary: bool = Field(description="Whether any summary content is present.")
    has_gi: bool = Field(description="Whether a grounded-insight artifact exists.")
    has_kg: bool = Field(description="Whether a knowledge-graph artifact exists.")
    has_moments: bool = Field(
        default=False,
        description="Whether the episode has a moment to play: an insight the Brief shows with a "
        "timed quote. Every Moments door reads this, not ``has_gi``.",
    )
    has_bridge: bool = Field(description="Whether a canonical-identity bridge artifact exists.")
    has_video: bool = Field(
        default=False,
        description="Whether the feed lists a video of the episode beside its audio "
        '(``podcast:alternateEnclosure``; PRD-049 FR1): the card\'s "Video" mark.',
    )
    color: str | None = Field(
        default=None,
        description="Per-user saved-item colour token, present only on favourited episodes"
        ". Null on catalog cards — it is a personal annotation, not corpus data.",
    )


class AppEpisodesResponse(BaseModel):
    """Paginated episode list for GET /api/app/episodes and /podcasts/{id}/episodes."""

    items: list[AppEpisodeSummary] = Field(default_factory=list)
    page: int = Field(ge=1, description="1-based page index for this response.")
    page_size: int = Field(ge=1, description="Requested page size.")
    total: int = Field(ge=0, description="Total episodes matching the filter.")
    has_more: bool = Field(description="Whether more pages exist after this one.")


class AppWhatsNewResponse(BaseModel):
    """Response for GET /api/app/whats-new — Home's What's new (operator 2026-10-07)."""

    items: list[AppEpisodeSummary] = Field(default_factory=list)
    scope: Literal["yours", "all"] = Field(
        description=(
            "'yours' = newest from the shows, topics, people, themes and storylines the listener "
            "follows; 'all' = the fallback when that is empty: newest across every show."
        )
    )


class AppRecommendedResponse(BaseModel):
    """Response for GET /api/app/recommended — Home's Recommended without listening history."""

    items: list[AppEpisodeSummary] = Field(default_factory=list)
    basis: Literal["interests", "none"] = Field(
        description=(
            "'interests' = ranked against what the listener follows and what their listening "
            "implies; 'none' = nothing to base picks on yet, and `items` is empty."
        )
    )


class AppExitEntry(BaseModel):
    """One reason the native app (or its WebView) ended, as the device recorded it (#2279)."""

    source: Literal["metrickit", "android_exit_info", "webview_terminated", "memory_warning"]
    reason: str = Field(pattern=r"^[a-z0-9_]{1,48}$", description="Platform reason, snake_case.")
    count: int = Field(default=1, ge=0, le=1_000_000)
    at: Optional[str] = Field(
        default=None, max_length=40, description="When it happened (or a MetricKit window end)."
    )
    app_state: Optional[Literal["foreground", "background", "background_audio"]] = Field(
        default=None, description="App state at the termination; background_audio = audio playing."
    )
    available_memory_mb: Optional[int] = Field(
        default=None, ge=0, le=1_000_000, description="iOS os_proc_available_memory(), in MB."
    )
    uptime_s: Optional[int] = Field(
        default=None, ge=0, le=31_536_000, description="App process uptime at the termination."
    )
    route: Optional[str] = Field(
        default=None,
        max_length=120,
        pattern=r"^/[A-Za-z0-9_.:/-]*$",
        description="Web route open at the termination: a path or pattern, no query or fragment.",
    )


class AppExitsBody(BaseModel):
    """A batch of app-exit records the native app forwards on its next launch (#2279)."""

    platform: Literal["ios", "android"]
    app_version: str = Field(default="", max_length=40)
    entries: list[AppExitEntry] = Field(default_factory=list, max_length=50)


class AppGraphEventsBody(BaseModel):
    """A fire-and-forget batch of graph-analytics events (usage / size-dynamics / breakage).

    Each event is a free-form object carrying at least an ``action`` (e.g. ``node_tap``,
    ``rail_nav``, ``redraw``, ``handoff_failed``); the rest of the payload is open so new event
    kinds don't need a schema change.
    """

    events: list[dict[str, Any]] = Field(
        default_factory=list, description="Graph events to append to the user's log."
    )


class AppQuote(BaseModel):
    """A verbatim quote supporting an insight."""

    text: str = Field(description="Verbatim quote text.")
    speaker: str | None = Field(default=None, description="Speaker name/id when attributed.")
    char_start: int | None = Field(default=None, description="Transcript char offset start.")
    char_end: int | None = Field(default=None, description="Transcript char offset end.")
    start_ms: int | None = Field(default=None, description="Quote start timestamp (ms).")
    end_ms: int | None = Field(default=None, description="Quote end timestamp (ms).")
    translated_from: str | None = Field(
        default=None,
        description="Source language code when the quote's text is a machine translation "
        "(D-36 slice b); None when it is what was said.",
    )


class AppInsight(BaseModel):
    """A grounded insight with its supporting quotes (GIL projection)."""

    id: str = Field(description="Insight node id.")
    text: str = Field(description="Insight text.")
    grounded: bool = Field(description="Whether the insight has >=1 supporting quote.")
    insight_type: str | None = Field(
        default=None, description="claim/recommendation/observation/... when set."
    )
    confidence: float | None = Field(default=None, description="Extractor confidence when set.")
    grounding_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "The best NLI entailment score among the insight's supporting quotes, 0 to 1; absent "
            "when the insight is not grounded (GI 4.0). Filled by the build that grounds insights; "
            "``confidence`` keeps its own meaning."
        ),
    )
    position_hint: str | None = Field(default=None, description="Temporal position hint when set.")
    # Route-and-tag (#1191): surfaces sort by salience desc and may cap at
    # gi_surface_default_limit. Optional so pre-3.1 artifacts (no fields) still project.
    salience: float | None = Field(
        default=None,
        description="Ranking score (tier x grounded x surfaceable); higher = first.",
    )
    rank: int | None = Field(
        default=None, description="Within-episode salience rank (0 = highest) when set."
    )
    routing_tag: str | None = Field(
        default=None,
        description="surface | connect | drop; 'drop' is filtered server-side.",
    )
    tier: int | None = Field(
        default=None, description="Value-gate tier: 3 CORE, 2 USEFUL, 1 MINOR, 0 FILLER."
    )
    # #2032 topic -> insight -> episode-moment: the source episode + the supporting quote's start,
    # so a perspective insight can link to `/episode/:slug?t=<start_ms/1000>`. Only populated where
    # the projection has them (topic perspectives); None elsewhere / for ungrounded insights.
    episode_slug: str | None = Field(
        default=None, description="Source episode slug, for a jump-to-moment link (#2032)."
    )
    start_ms: int | None = Field(
        default=None, description="Supporting quote's start (ms) — the moment to jump to (#2032)."
    )
    attributed: bool = Field(
        default=True,
        description=(
            "False when no named person said it (#2198): shown only as an episode panel's fallback "
            "when the episode has no attributed insight, and rendered as 'speaker not identified'."
        ),
    )
    quotes: list[AppQuote] = Field(default_factory=list)
    translated_from: str | None = Field(
        default=None,
        description="Source language code when the insight's supporting quote is a machine "
        "translation (D-36 slice b).",
    )


class AppInsightsResponse(BaseModel):
    """Response for GET /api/app/episodes/{slug}/insights."""

    episode_slug: str = Field(description="Stable episode slug.")
    insights: list[AppInsight] = Field(default_factory=list)


class AppMoment(BaseModel):
    """One moment of the quick-listening reel: an insight and the clip that plays for it."""

    insight_id: str = Field(description="Insight node id.")
    text: str = Field(description="The point the moment makes (the insight text).")
    speaker: str | None = Field(default=None, description="Who says it, when named.")
    start_ms: int = Field(description="Clip start on the episode's original audio timeline.")
    end_ms: int = Field(description="Clip end (exclusive); at most the configured cap after start.")
    play_start_ms: int | None = Field(
        default=None,
        description=(
            "Where the clip starts in the audio the host serves NOW, when that differs from the "
            "transcript's timeline (#2359: hosts that insert ads at fetch time). Players seek here."
        ),
    )
    play_end_ms: int | None = Field(default=None, description="Where it ends in the served audio.")
    clip_text: str = Field(default="", description="Transcript of what plays.")
    translated_from: str | None = Field(
        default=None,
        description="Source language code when the moment's quote is a machine translation "
        "(D-36 slice b); the audio is the original.",
    )


class AppAudioCheckpoint(BaseModel):
    """One window of the original's fingerprint."""

    t: float = Field(description="Where the window starts, in transcript (original) seconds.")
    kind: Literal["talk_start", "after_ad", "interval"]
    frames: str = Field(
        description="base64 int8, frames × bands: per 20 ms frame, log energy in each band "
        "with the frame's mean removed, times ``scale``."
    )
    has_long: bool = Field(
        default=False,
        description="A long window starts here too (GET .../audio-reference/long/{index}): what "
        "the app searches when the offset after this break changed.",
    )


class AppAudioLongWindow(BaseModel):
    """Response for GET /api/app/episodes/{slug}/audio-reference/long/{index}: one checkpoint's long
    window, ``reach_s`` either side of a guess plus the probe the app downloads."""

    episode_slug: str
    index: int
    t: float
    frames: str = Field(description="As a checkpoint's frames, for the whole long window.")


class AppAudioReference(BaseModel):
    """Response for GET /api/app/episodes/{slug}/audio-reference: what the app
    lines its own stream up against, to play every time in sync whatever ads the host inserted."""

    episode_slug: str
    version: int
    sample_rate: int = Field(description="Hz the audio is decoded at before fingerprinting.")
    hop: int = Field(description="Samples per frame.")
    nfft: int
    bands: int
    scale: float
    window_s: float
    reach_s: float = Field(default=0.0, description="How far a long window reaches either side.")
    probe_s: float = Field(
        default=0.0, description="Seconds of stream to search a long window with."
    )
    duration_s: float = Field(description="Length of the original we transcribed.")
    checkpoints: list[AppAudioCheckpoint] = Field(default_factory=list)


class AppMomentsResponse(BaseModel):
    """Response for GET /api/app/episodes/{slug}/moments — in timeline order."""

    episode_slug: str = Field(description="Stable episode slug.")
    moments: list[AppMoment] = Field(default_factory=list)
    total_seconds: float = Field(default=0.0, description="Sum of the clips' lengths.")


class AppEntity(BaseModel):
    """A KG person/org entity mentioned in an episode."""

    id: str = Field(description="Canonical entity id (person:{slug} / org:{slug}).")
    name: str = Field(description="Display name.")
    kind: Literal["person", "org", "object"] = Field(
        description="Entity kind. `object` (KG schema 2.1, #2057) is a named thing that is "
        "neither a person nor a body of people — an event, place, creative work or product."
    )
    role: str | None = Field(
        default=None,
        description="Speaker role in this episode's KG (host / guest / mentioned); null when "
        "the node carries no role (orgs, older artifacts).",
    )
    episode_scoped: bool = Field(
        default=False,
        description="True when this person is identified only WITHIN this episode — a single-token "
        "name (#1685) that names one person here and nobody globally, so there is no corpus-wide "
        "entity behind it. Render the chip, but do not offer a tap into an entity card: the card "
        "would be empty. False for everyone with a global identity.",
    )
    image_url: str | None = Field(
        default=None,
        description="Served hosted-photo route (/api/app/persons/{id}/photo) when the web enricher "
        "hosts a photo for this person; null otherwise. Never the raw external URL (IP-leak).",
    )


class AppTopic(BaseModel):
    """A KG topic discussed in an episode (cluster fields for cluster-first grouping)."""

    id: str = Field(description="Canonical topic id (topic:{slug}).")
    label: str = Field(description="Topic display label.")
    cluster_id: str | None = Field(
        default=None,
        description="Corpus topic-cluster id (graph_compound_parent_id) when the topic belongs to "
        "a multi-member cluster; null for singletons. From search/topic_clusters.json.",
    )
    cluster_label: str | None = Field(
        default=None, description="Canonical label of the topic's cluster, when clustered."
    )
    cluster_size: int = Field(
        default=0, ge=0, description="Cross-corpus member count of the topic's cluster (0 if none)."
    )
    storyline_id: str | None = Field(
        default=None,
        description="Corpus THEME-cluster id (thc:{slug}) — topics discussed together "
        "(co-occurrence), distinct from the semantic cluster_id. Null when not in a theme. "
        "From enrichments/topic_theme_clusters.json.",
    )
    storyline_label: str | None = Field(
        default=None, description="Canonical label of the topic's storyline, when in one."
    )
    storyline_size: int = Field(
        default=0, ge=0, description="Member count of the topic's storyline (0 if none)."
    )


class AppStorylineRef(BaseModel):
    """A storyline an episode belongs to, as a navigable reference.

    Addressed by ``id`` = the cluster's anchor topic id, which is the param the client storyline
    route takes (``/storyline/:id``) — not the ``thc:`` id.
    """

    id: str = Field(description="Anchor topic id — the storyline route param.")
    label: str = Field(description="Storyline display label.")


class AppEpisodeRecap(BaseModel):
    """Response for GET /api/app/episodes/{slug}/recap — the post-episode recap.

    One reinforcement model assembled from artifacts we already produce: the episode's summary key
    points, its top salience-ranked insights, the single strongest attributed quote (the emotional
    anchor), plus the episode's key topics and the storylines it belongs to. The in-app panel
    (#2038) and, later, the daily digest email (#2039) render the SAME model so the two surfaces
    cannot drift. "More like this" is served by the existing ``/episodes/{slug}/related`` route, so
    this projection stays a pure read over one episode's own artifacts. Degrades gracefully — a thin
    corpus simply drops fields (empty insights, null quote, no topics), never an error.
    """

    slug: str = Field(description="Stable episode slug.")
    title: str | None = Field(default=None, description="Episode title.")
    podcast_title: str | None = Field(default=None, description="Feed/show display title.")
    artwork_url: str | None = Field(
        default=None, description="Preferred artwork (our local copy, medium size) when present."
    )
    audience: Optional[Literal["public", "review"]] = Field(
        default=None, description=AUDIENCE_FIELD_DESCRIPTION
    )
    key_points: list[str] = Field(
        default_factory=list, description="Summary bullet points — the gist to consolidate."
    )
    summary_text: str | None = Field(
        default=None,
        description="Full summary paragraph — a fallback lede when there are no bullets.",
    )
    insights: list[AppInsight] = Field(
        default_factory=list, description="Top insights by salience (drop-tagged excluded)."
    )
    signature_quote: AppQuote | None = Field(
        default=None,
        description="The strongest attributed quote — the memorable anchor. Null when the episode "
        "has no grounded, quoted insight.",
    )
    topics: list[AppTopic] = Field(
        default_factory=list,
        description="Key KG topics for the episode (chips into the topic card).",
    )
    storylines: list[AppStorylineRef] = Field(
        default_factory=list,
        description="Storylines the episode belongs to, linking to the storyline.",
    )
    has_gi: bool = Field(description="Whether a grounded-insight artifact exists.")


class AppEntitiesResponse(BaseModel):
    """Response for GET /api/app/episodes/{slug}/entities."""

    episode_slug: str = Field(description="Stable episode slug.")
    persons: list[AppEntity] = Field(default_factory=list)
    orgs: list[AppEntity] = Field(default_factory=list)
    objects: list[AppEntity] = Field(
        default_factory=list,
        description="Named things that are neither people nor organisations (#2057). Additive: "
        "a client that does not render them simply ignores the field. The backend must not "
        "silently DROP a first-class entity kind — deciding not to show something is a client "
        "choice, not a projection accident.",
    )
    topics: list[AppTopic] = Field(default_factory=list)


class AppEntityRef(BaseModel):
    """A resolved person/topic/org/storyline reference for entity-in-search."""

    id: str = Field(
        description=(
            "Canonical entity id — person:{slug} / topic:{slug} / org:{slug} / thc:{slug} "
            "(storyline)."
        )
    )
    kind: Literal["person", "topic", "organization", "storyline", "theme"] = Field(
        description="Which card to open."
    )
    label: str = Field(description="Display name / topic label / storyline label.")


class KeyVoice(BaseModel):
    """A person ranked among a user's key voices (wave-G) — how much of their corpus they carry."""

    id: str = Field(description="Canonical person id (person:{slug}).")
    kind: Literal["person"] = "person"
    label: str = Field(description="Display name.")
    episode_count: int = Field(description="Episodes in the user's corpus this person appears in.")
    image_url: str | None = Field(
        default=None,
        description="Served hosted-photo route when the web enricher hosts a photo, else null.",
    )


class KeyVoicesResponse(BaseModel):
    """GET /api/app/key-voices — the signed-in user's most-present people (per-user surfacing)."""

    voices: list[KeyVoice] = Field(default_factory=list)


class AppEntitySearchResponse(BaseModel):
    """Response for GET /api/app/entities/search — at most one exact/near-exact match."""

    query: str = Field(description="The query that was resolved.")
    entity: AppEntityRef | None = Field(
        default=None, description="The matched person/topic, or null when nothing matches."
    )


class AppPersonShow(BaseModel):
    """One show a person appears in, with their role *within that show*.

    A person can host one show and guest on another, so role is per-show — the aggregate
    ``AppPersonCard.role`` is only a headline summary. Used to render a person card's "Host of"
    section (their own shows) separately from appearances on other shows.
    """

    feed_id: str = Field(description="Owning feed id.")
    title: str = Field(description="Show display title.")
    role: str | None = Field(
        default=None,
        description="Aggregate role within this show (host / guest / mentioned); the strongest "
        "role the person holds across this show's episodes. Null when unknown.",
    )
    episode_count: int = Field(ge=0, description="Episodes of this show the person appears in.")
    audience: Optional[Literal["public", "review"]] = Field(
        default=None, description=AUDIENCE_FIELD_DESCRIPTION
    )


class AppPersonWeb(BaseModel):
    """Web-enrichment block for a person card (wave-G) — a short external bio + attribution.

    Present only when the ``person_web`` enricher has run and matched this person. Extractive
    (the source's own lead summary, not LLM-generated) and always carries attribution — the bio is
    the source's CC-BY-SA text, credited back to it."""

    bio: str = Field(description="Short external bio (the source's lead summary).")
    description: str | None = Field(
        default=None,
        description="One-line 'who is this' descriptor (e.g. 'American financier and politician'); "
        "a glanceable subtitle under the name. Null when the source carried none.",
    )
    source: str = Field(description="Provider label, e.g. 'wikipedia'.")
    source_url: str | None = Field(default=None, description="Link back to the source article.")
    image_url: str | None = Field(
        default=None,
        description="Photo URL. When the photo is hosted by us it is OUR served route "
        "(/api/app/persons/{id}/photo); null when no photo is hosted. We never expose the raw "
        "external URL (avoids the cross-origin IP leak) — only self-hosted photos are surfaced.",
    )
    license: str | None = Field(default=None, description="License of the bio text (attribution).")
    image_license: str | None = Field(
        default=None, description="License of the PHOTO (its own, not the article's)."
    )
    image_artist: str | None = Field(
        default=None, description="Photo author/credit (may contain HTML from the source)."
    )


class AppPersonCard(BaseModel):
    """Person profile card (GET /api/app/persons/{id}).

    KG-grounded over the whole corpus: ``episodes`` are those whose KG asserts this person's
    node; ``related_people`` / ``related_topics`` are the entities co-occurring most often
    within those episodes (descending). ``web`` is an OPTIONAL external bio + attribution from the
    ``person_web`` enricher (wave-G) — absent unless that enricher has run and matched.
    Empty/404 when the person appears in no episode's KG.
    """

    id: str = Field(description="Canonical person id (person:{slug}).")
    label: str = Field(description="Display name.")
    role: str | None = Field(
        default=None,
        description="Headline speaker role across the corpus (host / guest / mentioned); the "
        "strongest role the person holds in any episode KG. Null when unknown. Per-show roles "
        "live in ``shows``.",
    )
    shows: list[AppPersonShow] = Field(
        default_factory=list,
        description="Per-show role breakdown — every show the person appears in, each with their "
        "role there (host of one show, guest on another). Hosted shows first, then by footprint.",
    )
    episode_count: int = Field(ge=0, description="Episodes this person appears in.")
    counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Items per source type (content_type to items), whatever the listener's Show news "
            "setting (RFC-139 §1, §6); a type with none is absent. episode_count is its "
            "podcast_episode entry, kept as a deprecated alias until Player moves."
        ),
    )
    episodes: list[AppEpisodeSummary] = Field(
        default_factory=list, description="Appears-in episode cards (newest-first)."
    )
    episodes_total: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Length of the episode list being paged (``episodes_limit``/``episodes_offset``), so "
            "a client knows whether to ask for more. None when the full list was returned."
        ),
    )
    related_people: list[AppEntity] = Field(
        default_factory=list, description="People co-appearing most often (descending)."
    )
    related_topics: list[AppTopic] = Field(
        default_factory=list,
        description="Topics co-occurring most often (descending); cluster-enriched.",
    )
    web: AppPersonWeb | None = Field(
        default=None,
        description="Optional external bio + attribution (person_web enricher, wave-G). Null when "
        "the enricher hasn't run or found nothing for this person.",
    )


class AppOrgWeb(BaseModel):
    """Web-enrichment block for an org card (#2035, org_web enricher) — a short external
    description + logo + attribution, the org analog of :class:`AppPersonWeb`.

    Present only when the ``org_web`` enricher has run and matched this org. Extractive (the
    source's own text) and always attributed. Leaner than the person block: orgs get a one-line
    description + optional basic facts, and a logo only when its license resolves (many company
    logos are non-free, so the logo is often absent even when the description is present)."""

    description: str | None = Field(
        default=None, description="One-line 'what is this org' descriptor (source's own)."
    )
    summary: str | None = Field(
        default=None, description="Short external summary paragraph, when the source carries one."
    )
    source: str = Field(description="Provider label, e.g. 'wikidata'.")
    source_url: str | None = Field(default=None, description="Link back to the source entity.")
    logo_url: str | None = Field(
        default=None,
        description="Served route for the hosted logo, or null when none is hosted (no resolvable "
        "license / not found). Company logos are frequently non-free, so this is often null.",
    )
    logo_license: str | None = Field(default=None, description="License of the hosted logo.")
    founded: str | None = Field(default=None, description="Founding year/date, when known.")
    industry: str | None = Field(default=None, description="Industry/sector label, when known.")
    website: str | None = Field(default=None, description="Official site URL, when known.")


class AppOrgCard(BaseModel):
    """Organization card (#2031; GET /api/app/organizations/{id}).

    KG-grounded: ``episodes`` are those whose KG mentions this org (MENTIONS_ORG); the
    ``related_*`` lists are the entities co-occurring most often within those episodes
    (descending). ``web`` is an OPTIONAL external description + logo + attribution from the
    ``org_web`` enricher (#2035) — absent unless it has run and matched. Empty/404 when the org
    appears in no episode's KG.
    """

    id: str = Field(description="Canonical org id (org:{slug}).")
    label: str = Field(description="Display name.")
    episode_count: int = Field(ge=0, description="Episodes this org is mentioned in.")
    counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Items per source type (content_type to items), whatever the listener's Show news "
            "setting (RFC-139 §1, §6); a type with none is absent. episode_count is its "
            "podcast_episode entry, kept as a deprecated alias until Player moves."
        ),
    )
    episodes: list[AppEpisodeSummary] = Field(
        default_factory=list, description="Mentioned-in episode cards (newest-first)."
    )
    episodes_total: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Length of the episode list being paged (``episodes_limit``/``episodes_offset``), so "
            "a client knows whether to ask for more. None when the full list was returned."
        ),
    )
    related_people: list[AppEntity] = Field(
        default_factory=list, description="People co-occurring most often (descending)."
    )
    related_orgs: list[AppEntity] = Field(
        default_factory=list, description="Other orgs co-occurring most often (descending)."
    )
    related_topics: list[AppTopic] = Field(
        default_factory=list,
        description="Topics co-occurring most often (descending); cluster-enriched.",
    )
    web: AppOrgWeb | None = Field(
        default=None,
        description="Optional external description + logo + attribution (org_web enricher, #2035). "
        "Null when the enricher hasn't run or found nothing for this org.",
    )


class AppClusterMember(BaseModel):
    """One topic inside a grouping, with what makes it belong there.

    Not :class:`AppTopic`: that is the shape of a topic ON AN EPISODE and is embedded all over the
    API, so hanging grouping-only fields off it would carry `episode_count` and `anchor` into every
    topic list that has no use for either.
    """

    id: str = Field(description="Canonical topic id (topic:{slug}).")
    label: str = Field(description="Topic display label.")
    episode_count: int = Field(
        default=0, ge=0, description="Episodes of THIS member within the grouping's corpus."
    )
    anchor: bool = Field(
        default=False,
        description=(
            "The member holding the grouping together — highest co-occurrence lift. STORYLINES "
            "only: a theme groups topics that mean the same thing, which is a symmetric relation "
            "with no centre, so every theme member has anchor=False."
        ),
    )
    lead: bool = Field(
        default=False,
        description=(
            "The first row (operator 2026-10-15): a storyline's anchor; a theme's member whose "
            "name the theme carries, else its biggest. The rest follow by movement — new and "
            "growing, steady, fading, gone — biggest first within each."
        ),
    )
    first_seen: str | None = Field(
        default=None, description="Publish date (YYYY-MM-DD) of this member's earliest episode."
    )
    last_seen: str | None = Field(
        default=None, description="Publish date of this member's most recent episode."
    )
    trend: Literal["new", "growing", "steady", "fading", "gone"] = Field(
        default="steady",
        description=(
            "How this member's presence changed across the grouping's own timeline, split at its "
            "MEDIAN episode date. `new` = absent from the earlier half; `gone` = absent from the "
            "later half; `growing`/`fading` = a meaningful shift either way; `steady` otherwise. "
            "Self-relative on purpose, so it reads the same on a six-month corpus and a six-year "
            "one — a fixed window would call every member of a young corpus 'new'."
        ),
    )


class AppClusterPair(BaseModel):
    """The two members that co-occur most, and how often — a grouping's evidence in one line."""

    a_label: str = Field(description="First member's label.")
    b_label: str = Field(description="Second member's label.")
    shared_episode_count: int = Field(ge=1, description="Episodes discussing BOTH.")


class AppClusterCard(BaseModel):
    """A GROUPING of topics — a theme or a storyline.

    One shape for both, because a reader meets one kind of object: a set of topics with
    members, episodes and voices. They differ only in how membership is decided —
    `tc:` groups topics that MEAN the same thing, `thc:` groups topics that keep coming up
    TOGETHER — and that difference is a sentence on the page, not a different schema.

    Served by GET /api/app/themes/{id} and GET /api/app/storylines/{id}.

    A **theme** is a set of topics that MEAN the same thing — cosine similarity over topic
    embeddings, from ``topic_clusters.json``. It is a GROUPING, not an entity: it never appears as
    a node on an episode, which is why it cannot be served by the topic card. Asking
    ``/api/app/topics/tc:something`` returned an empty page for exactly that reason.

    ``episodes`` is the UNION across every member topic, de-duplicated — that merge is the whole
    reason a theme has a page. Searching one member misses the others, which is the problem a
    similarity grouping exists to solve; a list showing only one member's episodes would not solve
    it. (The storyline page still shows its ANCHOR topic's episodes rather than a union; it has the
    same gap and is not fixed here.)
    """

    id: str = Field(description="The cluster's graph_compound_parent_id (tc:… or thc:…).")
    label: str = Field(description="Canonical label for the grouping.")
    member_topics: list[AppClusterMember] = Field(
        default_factory=list,
        description=(
            "Member topics. STORYLINES are ordered by co-occurrence lift — what holds the "
            "grouping together — rather than by size; THEMES have no such measure (meaning the "
            "same thing is symmetric) and fall back to episode count."
        ),
    )
    episode_count: int = Field(
        default=0, ge=0, description="Distinct episodes across ALL member topics."
    )
    counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Items per source type (content_type to items), whatever the listener's Show news "
            "setting (RFC-139 §1, §6); a type with none is absent. episode_count is its "
            "podcast_episode entry, kept as a deprecated alias until Player moves."
        ),
    )
    episodes: list[AppEpisodeSummary] = Field(
        default_factory=list, description="Episodes discussing ANY member topic, newest first."
    )
    episodes_total: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Length of the episode list being paged (``episodes_limit``/``episodes_offset``), so "
            "a client knows whether to ask for more. None when the full list was returned."
        ),
    )
    related_people: list[AppEntity] = Field(
        default_factory=list,
        description="People co-occurring most often across the grouping's episodes (descending).",
    )
    strongest_pair: AppClusterPair | None = Field(
        default=None,
        description=(
            "The most co-occurring pair of members. Storylines only: it states WHY the grouping "
            "exists ('these two keep turning up together'), which is not what a theme claims."
        ),
    )
    aliases: list[str] = Field(
        default_factory=list,
        description=(
            "Storylines only: names this storyline had before (a name changes only "
            "after another led for 60 days). Empty for a theme."
        ),
    )
    state: Literal["active", "quiet"] | None = Field(
        default=None,
        description=(
            "Storylines only: ``quiet`` when no new episode has joined for 90 days (it stays, "
            "and wakes with the next one). None for a theme or a pre-registry artifact."
        ),
    )
    last_active_at: str | None = Field(
        default=None,
        description="Storylines only: the day (YYYY-MM-DD) an episode last joined it.",
    )


class AppMonthCount(BaseModel):
    """Episodes published in one calendar month (``YYYY-MM``)."""

    month: str = Field(description="Calendar month, YYYY-MM.")
    count: int = Field(ge=0, description="Episodes in that month.")


class AppTopShow(BaseModel):
    """A show covering a topic, with how many of its episodes discuss it."""

    feed_id: str = Field(description="Show feed id.")
    title: str | None = Field(default=None, description="Show title.")
    count: int = Field(ge=0, description="Episodes of this show discussing the topic.")
    artwork_url: str | None = Field(default=None, description="The show's stored artwork, thumb.")
    image_url: str | None = Field(default=None, description="Feed-hosted image — fallback only.")
    audience: Optional[Literal["public", "review"]] = Field(
        default=None, description=AUDIENCE_FIELD_DESCRIPTION
    )


class AppTopicCard(BaseModel):
    """Topic card (GET /api/app/topics/{id}).

    KG-grounded: ``episodes`` are those whose KG asserts this topic; ``sibling_topics`` are the
    other members of this topic's corpus cluster (same theme, from ``topic_clusters.json``);
    ``related_people`` are the people co-occurring most often within the episodes-about
    (descending). Empty/404 when the topic appears in no episode's KG.
    """

    id: str = Field(description="Canonical topic id (topic:{slug}).")
    label: str = Field(description="Topic display label.")
    cluster_id: str | None = Field(
        default=None, description="Corpus cluster id (graph_compound_parent_id) when clustered."
    )
    cluster_label: str | None = Field(
        default=None, description="Canonical label of the topic's cluster, when clustered."
    )
    cluster_size: int = Field(
        default=0, ge=0, description="Cross-corpus member count of the topic's cluster (0 if none)."
    )
    sibling_topics: list[AppTopic] = Field(
        default_factory=list,
        description="Other topics in the same SEMANTIC ('Similar') cluster.",
    )
    storyline_id: str | None = Field(
        default=None,
        description="Corpus THEME-cluster id (thc:{slug}) — topics discussed together "
        "(co-occurrence), distinct from the semantic cluster_id.",
    )
    storyline_label: str | None = Field(
        default=None, description="Canonical label of the topic's storyline, when in one."
    )
    storyline_size: int = Field(
        default=0, ge=0, description="Member count of the topic's storyline (0 if none)."
    )
    storyline_sibling_topics: list[AppTopic] = Field(
        default_factory=list,
        description="Other topics in the same THEME ('discussed together') cluster.",
    )
    episode_count: int = Field(ge=0, description="Episodes this topic is discussed in.")
    counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Items per source type (content_type to items), whatever the listener's Show news "
            "setting (RFC-139 §1, §6); a type with none is absent. episode_count is its "
            "podcast_episode entry, kept as a deprecated alias until Player moves."
        ),
    )
    episodes: list[AppEpisodeSummary] = Field(
        default_factory=list, description="Episodes-about cards (newest-first)."
    )
    related_people: list[AppEntity] = Field(
        default_factory=list, description="People co-occurring most often (descending)."
    )
    episode_months: list[AppMonthCount] = Field(
        default_factory=list,
        description=(
            "Episodes per month across ALL of the topic's episodes (the activity sparkline), "
            "computed before paging so a paged card still draws the whole shape."
        ),
    )
    top_shows: list[AppTopShow] = Field(
        default_factory=list,
        description="The (up to 5) shows covering the topic most, over ALL its episodes.",
    )
    episodes_total: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Length of the episode list being paged (``episodes_limit``/``episodes_offset``), so "
            "a client knows whether to ask for more. None when the full list was returned."
        ),
    )
    conversation_arc_weeks: int = Field(
        default=0,
        ge=0,
        description=(
            "Weeks in the topic's conversation arc (GET /topics/{id}/conversation-arc), so a "
            "client can decide whether to show the arc before fetching it. 0 when no insight "
            "is ABOUT the topic, and always 0 under scope=mine (the arc is corpus-wide)."
        ),
    )


class AppTopicPerspective(BaseModel):
    """One speaker's take on a topic — their grounded insights (#1146)."""

    person_id: str = Field(description="Speaker person id (person:{slug}).")
    person_name: str = Field(description="Speaker display name.")
    image_url: str | None = Field(
        default=None,
        description="Served hosted-photo route when the web enricher hosts a photo, else null.",
    )
    insight_count: int = Field(ge=0, description="Number of this speaker's insights on the topic.")
    episode_count: int = Field(ge=0, description="Episodes in which they spoke on the topic.")
    insights: list[AppInsight] = Field(
        default_factory=list, description="Their insights on the topic (position-ordered)."
    )


class AppTopicPerspectivesResponse(BaseModel):
    """Multi-perspective synthesis: each speaker's take on a topic (#1146)."""

    topic_id: str = Field(description="Canonical topic id.")
    topic_label: str = Field(description="Topic display label.")
    perspective_count: int = Field(ge=0, description="Number of distinct speakers with a take.")
    perspectives: list[AppTopicPerspective] = Field(
        default_factory=list, description="Speakers' takes, most-insights first."
    )


class AppTopicConversationArcResponse(BaseModel):
    """Consumer projection of a topic's conversation arc — weekly volume × sentiment."""

    topic_id: str = Field(description="Canonical topic id.")
    weeks: list[CilTopicConversationArcWeek] = Field(
        default_factory=list, description="ISO-week buckets, oldest first."
    )


class AppInterestCluster(BaseModel):
    """One selectable interest cluster for the discovery picker."""

    id: str = Field(description="Cluster id (graph_compound_parent_id, e.g. 'tc:…').")
    label: str = Field(description="Cluster canonical label.")
    size: int = Field(ge=0, description="Cross-corpus member count (prevalence).")
    counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Items per source type (content_type to items), as the grouping's card counts them "
            "(relational_view.grouping_counts); a rail leaves out a grouping whose every type the "
            "listener's settings hide (RFC-139 §6)."
        ),
    )


class AppInterestClustersResponse(BaseModel):
    """Top themes for the picker (GET /api/app/themes)."""

    items: list[AppInterestCluster] = Field(default_factory=list)


class AppStoryline(BaseModel):
    """One THEME cluster ("storyline") — topics discussed together (co-occurrence lift).

    Followable as an interest (``id`` is the ``thc:`` token) and browsable on Home: tapping opens
    ``anchor_topic_id``'s card, whose "discussed together" set is the whole storyline.
    """

    id: str = Field(description="Theme-cluster id (graph_compound_parent_id, 'thc:{slug}').")
    label: str = Field(description="Storyline canonical label.")
    counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Items per source type (content_type to items), as the grouping's card counts them "
            "(relational_view.grouping_counts); a rail leaves out a grouping whose every type the "
            "listener's settings hide (RFC-139 §6)."
        ),
    )
    size: int = Field(ge=0, description="Member topic count.")
    anchor_topic_id: str = Field(description="Most-central member topic id — the card to open.")


class AppStorylinesResponse(BaseModel):
    """Top storylines for the Home rail + picker (GET /api/app/storylines)."""

    items: list[AppStoryline] = Field(default_factory=list)


class AppInterestHit(BaseModel):
    """One followable match for the Interests search box (GET /api/app/interests/search)."""

    id: str = Field(
        description="The interest token to follow — topic:{slug} / person:{slug} / tc:{slug} "
        "(theme) / thc:{slug} (storyline)."
    )
    kind: Literal["topic", "person", "theme", "storyline"]
    label: str
    anchor_topic_id: str | None = Field(
        default=None,
        description="Storylines only: the topic card a storyline opens on. Null otherwise.",
    )


class AppInterestSearchResponse(BaseModel):
    """Followables of one kind whose label contains the query, best match first."""

    query: str
    kind: str
    items: list[AppInterestHit] = Field(default_factory=list)


class AppTrendingEntity(BaseModel):
    """One trending entity (momentum) — velocity (rising) + volume (recent level)."""

    entity_id: str = Field(description="Namespaced id (topic:/tc:/thc:/person:, slug, or feed_id).")
    kind: str = Field(description="topic|theme|storyline|person|episode|show|insight.")
    label: str = Field(description="Display label.")
    velocity: float = Field(description="Rising signal: recent-window rate ÷ prior rate.")
    volume: float = Field(description="Recent activity level (mentions in the window).")
    heating_up: bool = Field(description="velocity ≥ τ AND total ≥ floor.")
    total: int = Field(
        description="Mentions inside the selected trend window (the min_total floor)."
    )
    series: list[int] = Field(default_factory=list, description="Weekly counts (the sparkline).")
    role: str | None = Field(
        default=None,
        description="Headline speaker role (host / guest / mentioned) for person entities; null "
        "for non-person kinds and people whose KG nodes carry no role.",
    )
    window: str = Field(
        default="3m", description="Trend window this row was ranked under (1m|3m|6m|1y)."
    )
    image_url: str | None = Field(
        default=None,
        description="Served hosted-photo route for a person entity when the web enricher hosts a "
        "photo; null for non-person kinds and people without a hosted photo.",
    )
    size: int | None = Field(
        default=None,
        description="For a theme (tc:) entity: how many topics it holds. Null for other kinds.",
    )
    anchor_topic_id: str | None = Field(
        default=None,
        description=(
            "For a storyline (thc:) entity: its most-central member topic. That is the CLICK "
            "TARGET — a storyline is read as its anchor topic's card, there being no dedicated "
            "storyline endpoint. Null for every other kind, and for a storyline whose anchor "
            "cannot be resolved, which means the row is not openable and the client must say so "
            "rather than navigate somewhere empty."
        ),
    )


class AppReasonQuote(BaseModel):
    """A quote said in an episode, and where — the grounding of a reason."""

    text: str = Field(description="The quote, verbatim from the transcript (cut for a card).")
    episode_slug: str = Field(description="The episode it is said in.")
    speaker: str | None = Field(default=None, description="Who says it, when named.")
    start_ms: int | None = Field(default=None, description="Where it starts: play from here.")
    insight_id: str | None = Field(default=None, description="The insight it grounds, if any.")


class AppReasonSubject(BaseModel):
    """What links a recommendation to its reason."""

    kind: Literal["topic", "person", "storyline", "show"]
    id: str
    label: str


class AppReasonCapture(BaseModel):
    """The listener's own capture that seeded a recommendation."""

    kind: Literal["highlight", "note", "save"]
    episode_slug: str
    text: str | None = None
    start_ms: int | None = None


class AppReason(BaseModel):
    """Why a recommendation is here — the shape every Discover rail carries.

    Extractive only: the parts, never a written sentence (the client writes the words). ``quote``
    is null when nothing grounds the recommendation; the client then shows no quote rather than an
    invented one.
    """

    kind: Literal["rising_topic", "most_engaged", "captured", "thread", "person", "another_view"]
    quote: AppReasonQuote | None = None
    subject: AppReasonSubject | None = None
    capture: AppReasonCapture | None = None
    events: int | None = Field(
        default=None,
        description="most_engaged: distinct listeners who finished, captured, saved or opened it "
        "over the window.",
    )


class AppTrendingEpisodeCard(BaseModel):
    """One trending-episode quote card (GET /api/app/trending/episodes)."""

    why: AppReason
    episode: AppEpisodeSummary


class AppTrendingEpisodesResponse(BaseModel):
    """Trending episodes as quote cards — rising-topic and most-engaged, interleaved."""

    scope: str = Field(description="corpus | mine.")
    items: list[AppTrendingEpisodeCard] = Field(default_factory=list)


class AppDiscoverRail(BaseModel):
    """One page of one Discover rail (paged on the server, operator 2026-10-11)."""

    rail: str = Field(description="quotes | captured | thread | people | another_view.")
    items: list[AppTrendingEpisodeCard] = Field(default_factory=list)
    total: int = Field(ge=0, description="Cards the rail has in all (after the rails above).")
    fallback: bool = Field(
        default=False,
        description="Cold start: Everyone's cards standing in for an empty Mine — label them so.",
    )


class AppDiscoverRailsResponse(BaseModel):
    """Every rail's first page, in page order, one card per episode across the page."""

    scope: str = Field(description="mine | corpus.")
    rails: list[AppDiscoverRail] = Field(default_factory=list)


class AppReelClip(BaseModel):
    """One clip of a topic reel: a moment of an episode (the Moments picker's clip window)."""

    episode: AppEpisodeSummary
    insight_id: str
    text: str = Field(description="The moment's point (the insight).")
    quote_text: str = Field(description="What is said at the clip's start (transcript).")
    speaker: str | None = None
    start_ms: int
    end_ms: int
    play_start_ms: int | None = Field(
        default=None,
        description=(
            "Where the clip starts in the audio the host serves NOW, when that differs from the "
            "transcript's timeline (#2359: hosts that insert ads at fetch time). Players seek here."
        ),
    )
    play_end_ms: int | None = Field(default=None, description="Where it ends in the served audio.")
    heard: bool = Field(
        default=False,
        description="The listener has heard this clip to its end before (operator 2026-10-14).",
    )


class AppTopicReelResponse(BaseModel):
    """N minutes on a topic, theme or storyline: clips about it across episodes, back to back."""

    subject_id: str = Field(
        description="topic: / tc: (theme) / thc: (storyline) id, or board:<collection id>."
    )
    subject_kind: Literal["topic", "theme", "storyline", "board"]
    subject_label: str
    minutes: int = Field(description="The budget asked for.")
    total_seconds: float = Field(description="What the reel actually runs — never the budget.")
    clips: list[AppReelClip] = Field(default_factory=list)


class AppPathStep(BaseModel):
    """One day of a "Learn X this week" path: an episode and its best clip on the subject."""

    day: int = Field(description="1-based day of the path this step opens on.")
    episode: AppEpisodeSummary
    insight_id: str
    text: str = Field(description="The clip's point (the insight).")
    quote_text: str = Field(description="What is said at the clip's start (transcript).")
    speaker: str | None = None
    start_ms: int
    end_ms: int
    play_start_ms: int | None = Field(
        default=None,
        description=(
            "Where the clip starts in the audio the host serves NOW, when that differs from the "
            "transcript's timeline (#2359: hosts that insert ads at fetch time). Players seek here."
        ),
    )
    play_end_ms: int | None = Field(default=None, description="Where it ends in the served audio.")
    unlocked: bool = Field(description="Its day has come (steps open one a day, never early).")
    done: bool


class AppLearningPath(BaseModel):
    """The listener's seven-day path through a topic, theme or storyline, frozen at its start."""

    subject_id: str
    subject_kind: Literal["topic", "theme", "storyline"]
    subject_label: str
    started_at: int = Field(description="When it started (epoch seconds).")
    day: int = Field(
        description="The newest open day, 1-based: today's, or later when days were opened early."
    )
    can_open_next: bool = Field(
        default=False, description="The newest open day is done and the next may be opened now."
    )
    next_opens_at: int | None = Field(
        default=None,
        description="When the next day opens by itself (epoch seconds; 24 h periods from the "
        "start); None with every day open.",
    )
    steps: list[AppPathStep] = Field(default_factory=list)
    finished_at: int | None = Field(
        default=None,
        description="When its last day was done (epoch seconds); None while unfinished. A finished "
        "path leaves Home's In progress at once; its week stays readable for a week, then only "
        "the history has it.",
    )


class AppLearnSubject(BaseModel):
    """A theme or storyline Discover offers a path through."""

    subject_id: str
    subject_kind: Literal["topic", "theme", "storyline"]
    subject_label: str
    steps: int = Field(description="How many days its path would have.")


class AppLearnResponse(BaseModel):
    """GET /discover/learn: the listener's paths, and what else they could start one on."""

    paths: list[AppLearningPath] = Field(default_factory=list)
    candidates: list[AppLearnSubject] = Field(
        default_factory=list, description="Empty at max_paths: a new path needs one stopped."
    )
    max_paths: int


class AppLearnStart(BaseModel):
    """POST /discover/learn: the subject to learn this week."""

    subject_id: str = Field(min_length=4, max_length=200, pattern=r"^(topic|tc|thc):")
    replace: str | None = Field(
        default=None,
        min_length=4,
        max_length=200,
        pattern=r"^(topic|tc|thc):",
        description="A path to stop in the same request (at max_paths).",
    )


class AppReelProgressIn(BaseModel):
    """PUT /discover/reel/progress: where an unfinished short listen is."""

    subject_id: str = Field(
        min_length=4, max_length=200, pattern=r"^((topic|tc|thc):|board:col_[a-z0-9]{1,32}$)"
    )
    index: int = Field(ge=0, le=500, description="The clip playing, 0-based.")
    clips: int = Field(ge=1, le=500)
    minutes: int = Field(default=15, ge=1, le=60, description="The reel's budget, to resume it.")


class AppReelProgress(BaseModel):
    """The last short listen left unfinished, to resume."""

    subject_id: str
    subject_kind: Literal["topic", "theme", "storyline", "board"]
    subject_label: str
    index: int = Field(description="The clip to resume at, 0-based.")
    clips: int
    minutes: int = 15
    updated_at: int
    episode: AppEpisodeSummary | None = Field(
        default=None, description="The episode of the clip it resumes at (its artwork, its title)."
    )
    speaker: str | None = None
    quote_text: str = ""


class AppLearningHistoryEntry(BaseModel):
    """One learning path that ended: finished (every day done) or left early."""

    subject_id: str
    subject_kind: Literal["topic", "theme", "storyline"]
    subject_label: str
    started_at: int = Field(description="When it started (epoch seconds).")
    ended_at: int = Field(description="When its last day was done, or when it was left.")
    days: int = Field(description="Days on the path.")
    done: int = Field(description="Days done.")
    outcome: Literal["finished", "left"]


class AppLearningHistory(BaseModel):
    """GET /discover/learn/history: every path that ended, the most recent first."""

    paths: list[AppLearningHistoryEntry] = Field(default_factory=list)


class AppInProgress(BaseModel):
    """GET /discover/in-progress: what the listener started and has not finished — Home's door."""

    paths: list[AppLearningPath] = Field(default_factory=list)
    reel: AppReelProgress | None = None


class AppReelTopic(BaseModel):
    """A topic, theme or storyline Discover offers a reel on."""

    subject_id: str
    subject_kind: Literal["topic", "theme", "storyline"]
    subject_label: str
    clips: int
    total_seconds: float


class AppReelTopicsResponse(BaseModel):
    """The topics of Discover's "15 minutes on…" row (each has a reel of at least two clips)."""

    scope: str = Field(description="mine | corpus — whose topics.")
    items: list[AppReelTopic] = Field(default_factory=list)


class AppSuggestLessItem(BaseModel):
    """One subject the listener asked Discover to suggest less of."""

    token: str = Field(description="topic: / person: / thc: / tc: id the card's reason named.")
    label: str = Field(description="Its display name when it was hidden, for Profile's list.")
    added_at: int = Field(description="When (epoch seconds).")


class AppSuggestLessBody(BaseModel):
    """POST /discover/suggest-less/{token} — the label shown on the card."""

    label: str = Field(min_length=1, max_length=200)


class AppGoneReference(BaseModel):
    """A reference the listener stored that no longer exists in the corpus (#2345)."""

    ref: str
    kind: str = Field(description="topic | person | theme | storyline | episode")


class AppGoneReferencesResponse(BaseModel):
    """The listener's stored references found gone by the last reference pass (#2345): shown
    muted, "No longer available", with a remove action. Empty before the first pass."""

    items: list[AppGoneReference] = Field(default_factory=list)


class AppSuggestLessResponse(BaseModel):
    """Everything the listener asked to see less of, oldest first."""

    items: list[AppSuggestLessItem] = Field(default_factory=list)


class AppTrendingResponse(BaseModel):
    """Trending entities of one kind (GET /api/app/trending) — read-time momentum vs today."""

    kind: str
    scope: str = Field(description="corpus | mine.")
    as_of_week: str = Field(description="ISO reference week the momentum is anchored to.")
    window: str = Field(default="3m", description="Trend window applied (1m|3m|6m|1y).")
    items: list[AppTrendingEntity] = Field(default_factory=list)
    total: int = Field(default=0, description="How many there are in all; items is one page.")


class AppCorpusTrendingResponse(BaseModel):
    """Operator global view (GET /api/corpus/trending) — top momentum per kind, corpus-wide."""

    as_of_week: str
    kinds: dict[str, list[AppTrendingEntity]] = Field(default_factory=dict)


# --- generous caps on per-user state (#51) --------------------------------------------------------
#
# Nothing was capped except a collection NAME, so a runaway client loop or a stray script could
# grow one account's files until that account's own reads degraded. Self-inflicted only — no
# cross-user blast radius — which is why the numbers are set high enough that no real user reaches
# one, not low enough to be "safe".
#
# Enforced in the REQUEST MODELS, so a violation is a 422 at the boundary. Truncating text somebody
# wrote, without telling them, would be the worse failure of the two.
#
# Applies to new writes only. Nothing already stored is trimmed: a cap that deletes what someone
# already wrote is a data-loss bug wearing a safety hat.
_MAX_NOTE_CHARS = 32_000
_MAX_QUOTE_CHARS = 8_000
_MAX_LABEL_CHARS = 500
_MAX_QUEUE_ITEMS = 500
_MAX_COLLECTION_ITEMS = 1_000
_MAX_COLLECTIONS = 200


class FavoriteAdd(BaseModel):
    """Body for PUT /api/app/favorites — save an item (idempotent on kind+ref).

    ``insight`` is NOT a favorite kind: an insight is a capture, saved via the highlights
    path, so a ``kind=insight`` PUT fails validation with a 422 (#1593).
    """

    kind: Literal["episode", "person", "topic", "show", "storyline", "theme"] = Field(
        description="Saveable kind."
    )
    ref: str = Field(description="Stable id within the kind (episode→slug; entity→id).")
    label: str | None = Field(
        default=None,
        max_length=_MAX_LABEL_CHARS,
        description="Display label (title / entity name).",
    )
    sublabel: str | None = Field(
        default=None,
        max_length=_MAX_LABEL_CHARS,
        description="Secondary label (show / episode / role).",
    )
    slug: str | None = Field(default=None, description="Episode slug to open.")


class AppFavoriteEntity(BaseModel):
    """A saved non-episode favorite (show / topic / person / storyline) — snapshot from the save."""

    kind: Literal["person", "topic", "show", "storyline", "theme"] = Field(
        description="Entity kind."
    )
    ref: str = Field(description="Stable entity id.")
    label: str = Field(description="Display name.")
    sublabel: str | None = Field(default=None, description="Secondary label (role / count).")
    color: str | None = Field(default=None, description="Per-user saved-item colour token.")


class FavoriteColorUpdate(BaseModel):
    """Body for PATCH /api/app/favorites/{kind}/{ref} — set (token) or clear (null) the colour."""

    color: str | None = Field(
        default=None,
        max_length=32,
        description="Colour token (short palette id), or null to clear.",
    )


def _paged_only(value: Any) -> bool:
    """``exclude_if`` for fields that exist only on a PAGED response.

    An unpaged response is what clients before 1.0.3 read, and it stays exactly what it was: the
    paging fields are left out, not sent as null.
    """
    return value is None


class AppFavoritesResponse(BaseModel):
    """The user's favorites (GET/PUT/DELETE /api/app/favorites).

    Without query parameters GET returns every favourite, as it always has. With ``limit`` it
    returns one page of ONE filtered, sorted list, and fills ``total`` and ``counts``.
    """

    episodes: list[AppEpisodeSummary] = Field(default_factory=list)
    entities: list[AppFavoriteEntity] = Field(
        default_factory=list, description="Saved shows / topics / people / storylines."
    )
    total: int | None = Field(
        default=None,
        exclude_if=_paged_only,
        description="Paged requests only: how many favourites match the query (all pages).",
    )
    counts: dict[str, int] | None = Field(
        default=None,
        exclude_if=_paged_only,
        description=(
            "Paged requests only: matches per kind (episode / show / topic / person / theme / "
            "storyline) under the same q and colour, ignoring ``kind`` — what the type chips "
            "and section headings show."
        ),
    )


class AppFavoriteRef(BaseModel):
    """One saved item, identity only (GET /api/app/favorites/refs)."""

    kind: str = Field(description="episode / show / topic / person / theme / storyline.")
    ref: str = Field(description="Episode slug or entity id.")
    color: str | None = Field(default=None, description="Per-user saved-item colour token.")


class AppFavoriteRefsResponse(BaseModel):
    """Every saved item's identity — for "is this saved?" anywhere in the app, without hydrating."""

    items: list[AppFavoriteRef] = Field(default_factory=list, description="Newest first.")


class InterestsResponse(BaseModel):
    """The user's saved interest cluster ids (GET /api/app/interests)."""

    items: list[str] = Field(default_factory=list, description="Ordered cluster ids (tc:…).")


class CompletedResponse(BaseModel):
    """Episodes the user has marked played (GET/PUT/DELETE /api/app/completed)."""

    slugs: list[str] = Field(default_factory=list, description="Episode slugs marked played.")


class InterestsUpdate(BaseModel):
    """Body for PUT /api/app/interests."""

    items: list[str] = Field(default_factory=list, description="Cluster ids to save.")


# --- P2 Capture: highlights + notes ---


_CLIENT_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
"""Shape of a client-minted capture id (#1925).

Deliberately narrow: these ids are echoed into responses, used as dict keys in the resurfacing
schedule, and compared against server-minted ones, so anything that is not a plain token has no
business here.
"""


class HighlightCreate(BaseModel):
    """Body for POST /api/app/highlights — capture a moment, span, or saved insight."""

    episode_slug: str = Field(description="Episode the highlight belongs to.")
    kind: Literal["span", "moment", "insight"] = Field(description="Capture kind.")
    start_ms: int | None = Field(
        default=None, ge=0, description="Anchor start (ms); the stable key."
    )
    end_ms: int | None = Field(
        default=None, ge=0, description="Anchor end (ms); None for a moment."
    )
    char_start: int | None = Field(default=None, ge=0, description="Transcript char offset start.")
    char_end: int | None = Field(default=None, ge=0, description="Transcript char offset end.")
    segment_ids: list[str] = Field(default_factory=list, description="Overlapping segment ids.")
    quote_text: str | None = Field(
        default=None, max_length=_MAX_QUOTE_CHARS, description="Captured verbatim text (spans)."
    )
    speaker: str | None = Field(default=None, description="Speaker label when known.")
    source_insight_id: str | None = Field(
        default=None, description="GIL insight id (insight kind)."
    )
    translated_from: str | None = Field(
        default=None,
        description="Source language code when the captured text is a machine translation (D-36 "
        "slice b). Sent by the client, which knows which rendering it showed: an English span of a "
        "Spanish episode is translated, the same span captured from `?lang=es` is not. Stored with "
        "the capture so every copy of the quote (export, digest, share card) can say so.",
    )
    color: str | None = Field(default=None, description="Highlight colour/label token.")
    source: Literal["episode", "moment", "learn"] | None = Field(
        default=None,
        description=(
            "Where it was saved (operator 2026-10-12): a full episode, a short listen, or a "
            "learning day. Stats only; omitted counts as an episode."
        ),
    )
    client_id: str | None = Field(
        default=None,
        pattern=_CLIENT_ID_PATTERN,
        description=(
            "Client-minted id, making this POST idempotent (#1925). A capture made offline is "
            "queued and replayed; without a key, a retry whose response was lost creates a "
            "DUPLICATE. Re-posting a client_id that already exists returns the EXISTING "
            "highlight unchanged (200, not 201) — a replay of the same create is the same create. "
            "Omit it and the server mints one, exactly as before."
        ),
    )

    @model_validator(mode="after")
    def _window_must_not_be_inverted(self) -> "HighlightCreate":
        """``end_ms >= start_ms`` (#34.8). Each field was bounded alone; the PAIR was not.

        An inverted window makes the re-anchor overlap test near-vacuous — the span matches no
        segment, or matches by accident — and the highlight then re-anchors to nothing while
        reporting success. Rejecting it at the edge is cheaper than reasoning about what an
        end-before-start span means at every consumer.
        """
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError(
                f"end_ms ({self.end_ms}) must be >= start_ms ({self.start_ms}); "
                "an inverted window cannot anchor to anything"
            )
        if self.translated_from is not None:
            from podcast_scraper.languages import normalize_language_tag

            code = normalize_language_tag(self.translated_from)
            if not code:
                raise ValueError(f"translated_from {self.translated_from!r} is not a language tag")
            self.translated_from = None if code == "en" else code
        return self


class HighlightUpdate(BaseModel):
    """Body for PATCH /api/app/highlights/{id} — edit colour / captured text (all optional)."""

    color: str | None = Field(default=None, description="New colour/label token.")
    quote_text: str | None = Field(
        default=None, max_length=_MAX_QUOTE_CHARS, description="Edited captured text."
    )


class Highlight(BaseModel):
    """A saved highlight (response item)."""

    id: str = Field(description="Opaque highlight id.")
    episode_slug: str = Field(description="Episode the highlight belongs to.")
    kind: Literal["span", "moment", "insight"] = Field(description="Capture kind.")
    start_ms: int | None = Field(default=None, description="Anchor start (ms).")
    end_ms: int | None = Field(default=None, description="Anchor end (ms).")
    char_start: int | None = Field(default=None, description="Transcript char offset start.")
    char_end: int | None = Field(default=None, description="Transcript char offset end.")
    segment_ids: list[str] = Field(default_factory=list, description="Overlapping segment ids.")
    quote_text: str | None = Field(default=None, description="Captured verbatim text.")
    speaker: str | None = Field(default=None, description="Speaker label when known.")
    source_insight_id: str | None = Field(
        default=None, description="GIL insight id (insight kind)."
    )
    translated_from: str | None = Field(
        default=None,
        description="Source language code when the captured text is a machine translation.",
    )
    color: str | None = Field(default=None, description="Highlight colour/label token.")
    source: Literal["episode", "moment", "learn"] | None = Field(
        default=None, description="Where it was saved: episode, moment (short listen) or learn."
    )
    created_at: int = Field(description="Unix time captured.")
    anchor_status: str | None = Field(
        default=None, description="'anchored' | 'drifted' after a re-anchor; None until re-scraped."
    )
    retired: bool = Field(
        default=False,
        description=(
            "True when the user stopped this highlight resurfacing. Joined from the resurfacing "
            "state on READ, exactly like anchor_status — it is not stored on the highlight. Saved "
            "renders it so retiring is reversible from the one place that lists every capture."
        ),
    )
    graph_refs: list[AppEntityRef] = Field(
        default_factory=list,
        description="Canonical person/topic refs (#1419) — the highlight as a graph node.",
    )


class HighlightsResponse(BaseModel):
    """The user's highlights (GET/POST/PATCH/DELETE /api/app/highlights).

    GET with ``limit`` (1.0.3) pages by EPISODE: ``items`` are the highlights of one page of
    episodes, and the four paging fields below are filled. Without it they are left out.
    """

    items: list[Highlight] = Field(default_factory=list)
    total: int | None = Field(
        default=None, exclude_if=_paged_only, description="Paged: matching highlights, all pages."
    )
    episode_total: int | None = Field(
        default=None, exclude_if=_paged_only, description="Paged: episodes with a match."
    )
    episode_counts: dict[str, int] | None = Field(
        default=None,
        exclude_if=_paged_only,
        description="Paged: matching highlights per episode on this page (items may hold fewer).",
    )
    notes: list[Note] | None = Field(
        default=None,
        exclude_if=_paged_only,
        description="Paged: the notes on the highlights in ``items``.",
    )


class NoteCreate(BaseModel):
    """Body for POST /api/app/notes — attach free text to a highlight, insight, or episode."""

    target: Literal[
        "highlight", "insight", "episode", "show", "topic", "person", "storyline", "theme"
    ] = Field(description="What the note is on.")
    target_id: str = Field(description="Id/slug of the target.")
    text: str = Field(min_length=1, max_length=_MAX_NOTE_CHARS, description="Note body.")
    client_id: str | None = Field(
        default=None,
        pattern=_CLIENT_ID_PATTERN,
        description=(
            "Client-minted id, making this POST idempotent (#1925) — see HighlightCreate."
        ),
    )


class NoteUpdate(BaseModel):
    """Body for PATCH /api/app/notes/{id}."""

    text: str = Field(min_length=1, max_length=_MAX_NOTE_CHARS, description="Edited note body.")


class Note(BaseModel):
    """A saved note (response item)."""

    id: str = Field(description="Opaque note id.")
    target: Literal[
        "highlight", "insight", "episode", "show", "topic", "person", "storyline", "theme"
    ] = Field(description="What the note is on.")
    target_id: str = Field(description="Id/slug of the target.")
    text: str = Field(description="Note body.")
    created_at: int = Field(description="Unix time created.")
    updated_at: int = Field(description="Unix time last edited.")


class NotesResponse(BaseModel):
    """The user's notes (GET/POST/PATCH/DELETE /api/app/notes).

    GET with ``limit`` (1.0.3) returns one page and fills ``total`` and ``counts``; without it they
    are left out.
    """

    items: list[Note] = Field(default_factory=list)
    total: int | None = Field(
        default=None, exclude_if=_paged_only, description="Paged: matching notes, all pages."
    )
    counts: dict[str, int] | None = Field(
        default=None,
        exclude_if=_paged_only,
        description="Paged: matches per target kind under the same q, ignoring ``target``.",
    )
    highlights: list[Highlight] | None = Field(
        default=None,
        exclude_if=_paged_only,
        description=(
            "Paged: the highlights the page's highlight-notes are on — where such a note links "
            "to (episode + moment) and what it is about, without loading every highlight."
        ),
    )


# --- P3 Consolidation: consumer enrichment read surface (RFC-088 envelopes / #1121) ---


class AppEpisodeEnrichmentResponse(BaseModel):
    """Per-episode enrichment signals for the consumer (GET /api/app/episodes/{slug}/enrichment)."""

    slug: str = Field(description="Episode slug.")
    signals: dict[str, Any] = Field(
        default_factory=dict,
        description="Enricher id → its envelope `data` payload (only enrichers that ran OK).",
    )


class AppCorpusEnrichmentResponse(BaseModel):
    """Corpus-scope enrichment signals for the consumer (GET /api/app/corpus/enrichment)."""

    signals: dict[str, Any] = Field(
        default_factory=dict, description="Enricher id → its envelope `data` payload."
    )


# --- Lean corpus projections (#perf): server-side top-N / per-entity so the client
#     fetches KB, not the whole ~25 MB corpus-enrichment payload, to render a rail/card. ---


class AppStorylineMember(BaseModel):
    """A topic that belongs to a storyline (co-occurrence cluster)."""

    topic_id: str


class AppStorylineDetail(BaseModel):
    """A storyline (co-occurrence cluster) the trending rail colours and groups topics by."""

    graph_compound_parent_id: str | None = None
    canonical_label: str | None = None
    members: list[AppStorylineMember] = Field(default_factory=list)


class AppTrendingTopicRow(BaseModel):
    """A single rising topic, projected to only what the Home trending rail renders."""

    topic_id: str
    topic_label: str | None = None
    velocity_last_over_6mo: float = Field(
        default=0.0,
        description=(
            "Acceleration ratio (1.0 = flat). Shrunk toward flat on thin evidence (#1931) so it "
            "is honest, but it is NOT the ranking signal: a ratio cannot separate 'discussed "
            "once, recently' from 'discussed all year'. Use trend_score to order."
        ),
    )
    trend_score: float | None = Field(
        default=None,
        description=(
            "Recency-decayed mention volume scaled by weekly spread (#1931) — 'what is being "
            "talked about, lately, repeatedly'. This is what the rail sorts on. NULL (not 0.0) on "
            "an artifact written before #1931."
        ),
    )
    total: int = 0
    monthly_counts: dict[str, int] = Field(
        default_factory=dict, description="YYYY-MM → episode count, for the sparkline."
    )


class AppTrendingTopicsResponse(BaseModel):
    """Top-N rising topics for the Home rail (GET /api/app/corpus/trending-topics).

    Server-side filter (``velocity_last_over_6mo ≥ min_velocity`` and ``total ≥ min_total``),
    sort by velocity desc, and top-``limit`` — projecting away the ~25 MB of per-topic
    ``weekly_counts`` / full-corpus rows the rail never reads.
    """

    has_velocity_data: bool = Field(
        default=False,
        description=(
            "Whether the temporal_velocity enricher ran at all. Lets the client tell "
            "'no enricher → render nothing' from 'ran, nothing rising → show the quiet state'."
        ),
    )
    window_months: list[str] = Field(
        default_factory=list, description="Ordered YYYY-MM axis the monthly_counts are keyed on."
    )
    topics: list[AppTrendingTopicRow] = Field(default_factory=list)
    storylines: list[AppStorylineDetail] = Field(default_factory=list)


class AppEntitySignalsResponse(BaseModel):
    """Per-entity corpus signals for the consumer entity card (GET /api/app/corpus/entity-signals).

    The same shape as ``/corpus/enrichment`` ``signals``, but with every list pre-filtered to the
    rows that touch the focused person/topic — so the card fetches a few KB, not the whole corpus.
    The client keeps its own a/b orientation logic over this subset.
    """

    signals: dict[str, Any] = Field(
        default_factory=dict,
        description="Enricher id → its envelope `data`, with lists filtered to the focused entity.",
    )


# --- P3 Consolidation: spaced resurfacing + derived interests (#1123) ---


class ResurfacingItem(BaseModel):
    """A highlight due to resurface, with a reflection prompt (GET /api/app/resurfacing)."""

    highlight: Highlight = Field(description="The due highlight (jump-to-moment via its anchor).")
    reflection_prompt: str = Field(description="A deterministic, no-LLM reflection prompt.")


class ResurfacingResponse(BaseModel):
    """Due resurfacing items (empty when paused / nothing due).

    Ordered by episode — most recently listened-or-captured first, then newest capture within
    the episode. NOT most-overdue-first, which this replaced (see ``select_due``). Published in
    the OpenAPI schema, so a stale claim here misinforms every client and SDK.
    """

    items: list[ResurfacingItem] = Field(default_factory=list)
    paused: bool = Field(default=False, description="Whether the user has paused resurfacing.")
    total: int | None = Field(
        default=None, exclude_if=_paged_only, description="Paged (1.0.3): due items, all pages."
    )
    episode_total: int | None = Field(
        default=None, exclude_if=_paged_only, description="Paged: episodes with something due."
    )
    episode_counts: dict[str, int] | None = Field(
        default=None,
        exclude_if=_paged_only,
        description="Paged: due items per episode on this page (items may hold fewer).",
    )


class ResurfacingSettings(BaseModel):
    """Pacing settings (GET/PUT /api/app/resurfacing/settings)."""

    paused: bool = Field(default=False, description="Pause all resurfacing.")


class DerivedInterest(BaseModel):
    """An implicit interest token derived from the user's corpus."""

    token: str = Field(description="`person:<id>` / `topic:<id>` — same scheme as explicit follows")
    kind: Literal["person", "topic"] = Field(description="Entity kind.")
    label: str = Field(description="Display label.")
    count: int = Field(ge=1, description="How many heard∪captured episodes it occurs in.")
    weight: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Time-decayed score the RANKING order is built from (#24): each occurrence contributes "
            "`0.5 ** (age_days / 90)`, aged from the user's own most recent engagement. `count` "
            "stays the plain episode tally because that is what the UI says out loud; this is what "
            "decides which tokens make the top-k. Always <= `count`, equal only when every "
            "engagement landed at the same moment."
        ),
    )


class DerivedInterestsResponse(BaseModel):
    """Ranked implicit interests (GET /api/app/interests/derived)."""

    items: list[DerivedInterest] = Field(default_factory=list)


# --- Personal corpus — the unified definition (#1470) ---


class CorpusSummary(BaseModel):
    """GET /api/app/corpus — faceted membership counts + the current revision."""

    revision: int = Field(ge=0, description="Current corpus revision (change-log counter).")
    experienced_count: int = Field(ge=0, description="Heard ∪ highlights ∪ notes ∪ saved-insights.")
    saved_count: int = Field(ge=0, description="Whole-episode favorites not in `experienced`.")
    top_entities: list[DerivedInterest] = Field(
        default_factory=list, description="Top person/topic in the experienced corpus."
    )


class CorpusFacetEpisodesResponse(BaseModel):
    """GET /api/app/corpus/episodes?facet= — the episode slugs in a personal-corpus facet."""

    facet: Literal["experienced", "saved", "world"] = Field(
        description="Which membership facet; `world` is everything in the listener's mine."
    )
    slugs: list[str] = Field(default_factory=list)


class CorpusChangeEvent(BaseModel):
    """One change-log entry — an add or a tombstone (removal)."""

    seq: int = Field(ge=1, description="Monotonic revision at which this change happened.")
    kind: Literal["added", "removed"] = Field(description="Membership add or removal (tombstone).")
    facet: Literal["experienced", "saved"] = Field(description="Which facet changed.")
    ref: str = Field(description="Episode slug the change concerns.")


class CorpusChangesResponse(BaseModel):
    """GET /api/app/corpus/changes?since= — the delta a consumer (export) applies."""

    revision: int = Field(ge=0, description="Current revision after reconciling.")
    since: int = Field(ge=0, description="The cursor the caller supplied.")
    truncated: bool = Field(
        description="True when `since` predates the retained log → do a full re-export."
    )
    events: list[CorpusChangeEvent] = Field(default_factory=list)


class CorpusRankedEpisode(BaseModel):
    """One experienced episode with its strength score."""

    slug: str = Field(description="Episode slug.")
    strength: float = Field(ge=0.0, le=1.0, description="Corpus strength in [0,1] (within-user).")


class CorpusRankedResponse(BaseModel):
    """GET /api/app/corpus/ranked — experienced episodes, strongest first."""

    items: list[CorpusRankedEpisode] = Field(default_factory=list)


# --- MCP personal-access tokens (#1471) ---


class McpTokenMeta(BaseModel):
    """Token metadata — never the secret. (GET/DELETE /api/app/mcp/tokens)."""

    id: str = Field(description="Opaque token id (for revocation).")
    label: str = Field(description="User-chosen label (e.g. the agent name).")
    created_at: int = Field(description="Unix time created.")
    last_used_at: int | None = Field(default=None, description="Unix time last used, or null.")
    scope: str = Field(
        default="mcp:read",
        description='What the token may do, space-separated: "mcp:read" or "mcp:read mcp:write".',
    )
    expires_at: int | None = Field(default=None, description="Unix time it expires, or null.")


class McpTokensResponse(BaseModel):
    """The user's MCP tokens (metadata only)."""

    items: list[McpTokenMeta] = Field(default_factory=list)


class McpTokenCreate(BaseModel):
    """POST /api/app/mcp/tokens body."""

    label: str = Field(min_length=1, max_length=120, description="A label for the token/agent.")
    scope: Literal["mcp:read", "mcp:read mcp:write"] = Field(
        default="mcp:read", description="Read only (the default), or read and write."
    )
    expires_in_days: int = Field(default=90, ge=1, le=365, description="Days until it expires.")


class McpTokenCreated(BaseModel):
    """The created token — the plaintext is shown ONCE and never returned again."""

    token: str = Field(description="The secret bearer token. Copy it now; it is not stored.")
    meta: McpTokenMeta


class McpConnection(BaseModel):
    """One connected OAuth client (a remembered consent) — GET /api/app/mcp/connections."""

    client_id: str = Field(description="The OAuth client id.")
    client_name: str = Field(description="The client's registered display name.")
    scopes: list[str] = Field(default_factory=list, description="Scopes the user approved.")
    connected_at: int = Field(description="Unix time the consent was (last) granted.")
    last_used_at: int | None = Field(
        default=None,
        description=(
            "Unix time this client last made an authenticated request, or null when it never has "
            "(which also covers connections predating the use log). Coalesced to ~5min."
        ),
    )


class McpConnectionsResponse(BaseModel):
    """The user's connected OAuth agents (revocable)."""

    items: list[McpConnection] = Field(default_factory=list)


class McpConnectionConfig(BaseModel):
    """Connector wiring for the 'Connected agents' UI (GET /api/app/mcp/config)."""

    connector_url: str | None = Field(
        default=None, description="The remote MCP server URL to paste into a client, or null."
    )
    authorization_server: str | None = Field(
        default=None, description="The OAuth issuer URL when OAuth is enabled, else null."
    )
    oauth_enabled: bool = Field(
        default=False, description="Whether the per-user OAuth connector flow is configured."
    )


class McpVerifyBody(BaseModel):
    """POST /internal/mcp/verify body — the MCP server presents a bearer token."""

    token: str = Field(min_length=1, description="The presented MCP bearer token.")


class McpVerifyResponse(BaseModel):
    """The verified principal for a token, or an authenticated=false result."""

    authenticated: bool = Field(description="Whether the token resolved to an entitled user.")
    user_id: str | None = Field(default=None, description="The owning user id when authenticated.")
    mcp_access: bool = Field(default=False, description="Whether that user holds the entitlement.")
    analytics_id: str | None = Field(
        default=None,
        description=(
            "The user's pseudonymous analytics id (#2265) when authenticated, so the MCP server "
            "can attribute tool calls to a beta participant without ever handling an email or "
            "user_id in analytics."
        ),
    )
    scope: str | None = Field(
        default=None, description="The granted scope (e.g. 'mcp:read') when authenticated."
    )
    aud: str | None = Field(
        default=None,
        description="Audience (RFC 8707) the OAuth token is bound to; empty/None for a PAT.",
    )
    role: str | None = Field(
        default=None,
        description=(
            "The user's platform role (listener/creator/admin) when authenticated. Lets an "
            "MCP server scope by rank — e.g. the observability MCP admits admins only (#56)."
        ),
    )


# --- Delivery consent: per-TYPE × per-CHANNEL notification matrix (#1414 → wave-I) ---


class CommsChannels(BaseModel):
    """The delivery channels for one notification type. ``in_app`` (the inbox) defaults ON;
    ``email``/``push`` are outbound and opt-in (default OFF)."""

    email: bool = Field(default=False, description="Deliver this type as an email.")
    push: bool = Field(default=False, description="Deliver this type as an OS Web-Push.")
    in_app: bool = Field(default=True, description="Deliver this type to the in-app inbox.")


class CommsTypes(BaseModel):
    """The notification types, each tuned independently per channel."""

    digest: CommsChannels = Field(default_factory=CommsChannels)
    daily_recap: CommsChannels = Field(default_factory=CommsChannels)
    new_episodes: CommsChannels = Field(default_factory=CommsChannels)
    product: CommsChannels = Field(default_factory=CommsChannels)


class CommsSchedule(BaseModel):
    """The digest email cadence — not per-channel, so it sits outside the matrix."""

    cadence: Literal["weekly", "daily"] = Field(default="weekly", description="How often.")
    day_of_week: int = Field(default=6, ge=0, le=6, description="0=Mon … 6=Sun (weekly cadence).")
    hour: int = Field(default=13, ge=0, le=23, description="Local send hour (0-23).")
    paused: bool = Field(default=False, description="Temporarily pause without losing settings.")


class CommsSettings(BaseModel):
    """The user's full comms/consent state (GET /api/app/comms response)."""

    types: CommsTypes = Field(default_factory=CommsTypes)
    digest_schedule: CommsSchedule = Field(default_factory=CommsSchedule)
    email_verified: bool = Field(
        default=False, description="Identity-derived (OAuth); email delivery requires it."
    )
    timezone: str = Field(
        default="",
        description="IANA timezone (#2041), e.g. 'America/New_York'. Digests send at the user's "
        "local configured hour; empty = UTC fallback.",
    )
    unsubscribe_ref: str | None = Field(
        default=None,
        description="Opaque handle for the one-click unsubscribe link; minted on first save.",
    )


class CommsUpdate(BaseModel):
    """PUT /api/app/comms body. Send the FULL ``types`` matrix you want in effect — the server
    merges known type/channel keys, so a partial matrix silently resets the omitted cells to
    default. The client holds current state and PUTs it whole."""

    types: CommsTypes | None = Field(default=None)
    digest_schedule: CommsSchedule | None = Field(default=None)
    timezone: str | None = Field(
        default=None, description="IANA timezone to persist (#2041); omitted = leave unchanged."
    )


# --- In-app notification inbox (wave-I, the ``in_app`` channel) ---


class NotificationItem(BaseModel):
    """One in-app notification (GET /api/app/notifications item)."""

    id: str
    type: str = Field(description="Notification type (digest / new_episodes / product).")
    title: str
    body: str | None = Field(default=None)
    deep_link: str | None = Field(default=None, description="Relative in-app link to open.")
    read: bool = Field(default=False)
    created_at: int = Field(description="Unix seconds.")


class NotificationsResponse(BaseModel):
    """GET /api/app/notifications — the inbox + the unread count for the bell badge."""

    items: list[NotificationItem] = Field(default_factory=list)
    unread: int = Field(default=0)


class MarkReadResponse(BaseModel):
    """Result of a mark-read / mark-all-read write — the fresh unread count."""

    unread: int = Field(default=0)


class YourWeekResponse(BaseModel):
    """GET /api/app/your-week — the in-app view of the personal "Your Week" rollup.

    The SAME payload the email digest assembles (revisit + new-in-follows + trending-in-your-
    corpus), served synchronously and DECOUPLED from email consent: a user's own data is always
    visible in-app; the digest email toggle only governs the outbound email edge. ``sections`` is
    passed through verbatim from ``app_digest_personal.assemble_digest_payload`` — that assembler
    is the single source of truth for item shape, so it is not re-modelled here.
    """

    sections: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Ordered rollup sections (kind + items); empty when nothing is due yet.",
    )
    period_label: str = Field(description="Human window label, e.g. 'Aug 1 – 7'.")
    generated_at: str = Field(description="UTC ISO-8601 timestamp the rollup was assembled.")


class PushSubscription(BaseModel):
    """A W3C PushSubscription (POST /api/app/push/subscribe body). Stored opaquely."""

    model_config = ConfigDict(extra="allow")

    endpoint: str = Field(min_length=1, description="Push service endpoint URL (stable identity).")
    keys: dict[str, str] = Field(default_factory=dict, description="{p256dh, auth} — opaque to us.")
    #: Which transport this token belongs to; the delivery worker's DispatchingPushSender routes
    #: on it. Constrained because an unrecognised value is not caught anywhere else: the worker
    #: raises PermanentDeliveryError("no push sender configured for kind=...") and the envelope
    #: FAILS, so a client typo would persist a subscription that can never receive anything. 422
    #: at registration is the only place it is cheap to notice.
    #:
    #: Optional because the WEB path posts the raw W3C subscription JSON, which carries no kind;
    #: the worker defaults a missing value to "webpush" (`apns.py:148`). Native sends it
    #: explicitly — "fcm" on Android, "apns" on iOS.
    kind: Literal["webpush", "apns", "fcm"] | None = Field(
        default=None, description="Transport: webpush (default when absent), apns, or fcm."
    )


class PushUnsubscribeBody(BaseModel):
    """DELETE /api/app/push/subscribe body."""

    endpoint: str = Field(min_length=1, description="The subscription endpoint to remove.")


class PushSubscriptionsResponse(BaseModel):
    """Count only — endpoints are not echoed back."""

    count: int = Field(ge=0, description="How many active subscriptions the user has.")


class VapidKeyResponse(BaseModel):
    """GET /api/app/push/vapid-key — the public VAPID key the browser needs to subscribe."""

    key: str = Field(description="URL-safe base64 VAPID public key.")


# --- Collections / boards — the curation layer (#1417) ---


class CollectionReorder(BaseModel):
    """Body for ``PATCH /api/app/collections/order`` (CO.7) — the ids in the order the user set."""

    order: list[str] = Field(
        description=(
            "Collection ids, first to last. Ids omitted keep their relative place after "
            "these, so a stale client cannot drop a board created since it loaded."
        ),
    )


class Collection(BaseModel):
    """A user collection (GET/POST /api/app/collections)."""

    id: str = Field(description="Opaque collection id.")
    name: str = Field(description="Display name.")
    created_at: int = Field(description="Unix time created.")
    updated_at: int = Field(default=0, description="Unix time last modified (membership change).")
    count: int = Field(default=0, ge=0, description="Number of items in the collection.")
    cover_url: str | None = Field(
        default=None,
        description=(
            "Derived cover thumbnail (CO.6): the first episode/highlight member's artwork, cached "
            "on the row and recomputed on membership change so the list stays a single cheap read."
        ),
    )
    position: int | None = Field(
        default=None,
        description=(
            "Manual sort position (CO.7), 0-based. Null for a board the user has never reordered — "
            "those keep their newest-first place AFTER every positioned board. Not a timestamp: "
            "position 0 and a created_at epoch cannot share one sort key."
        ),
    )


class CollectionsContainingResponse(BaseModel):
    """GET /api/app/collections/containing — which boards already hold one item.

    A question ABOUT an item, so it is its own resource rather than a flag on ``Collection``: as a
    field it meant different things depending on how the collection was fetched, which needed a
    nullable tri-state to express and a doctrine to keep straight.
    """

    ids: list[str] = Field(
        default_factory=list, description="Collection ids holding the item ([] when none do)."
    )
    checked: bool = Field(
        description=(
            "Whether the lookup actually happened. FALSE when the user's collections file could "
            "not be read — an empty ``ids`` then means 'we could not look', NOT 'it is in none of "
            "them'. The second is what a user acts on by saving the item a second time, so it must "
            "never be inferred from a failed read."
        )
    )


class CollectionCreate(BaseModel):
    """POST /api/app/collections body."""

    name: str = Field(min_length=1, max_length=120, description="Collection name.")
    client_id: str | None = Field(
        default=None,
        description=(
            "Client-minted collection id (#2004). When supplied, the create is idempotent — a "
            "first write wins and a replay returns the existing row (200) — so an offline "
            "create-then-pin keeps working: the pinned item targets this same id."
        ),
    )


class CollectionsResponse(BaseModel):
    """The user's collections (newest-first)."""

    items: list[Collection] = Field(default_factory=list)


class CollectionItemBody(BaseModel):
    """POST /api/app/collections/{id}/items body — a typed reference."""

    kind: Literal[
        "highlight",
        "episode",
        "show",
        "search",
        "topic",
        "person",
        "link",
        # Groupings. A collection is "things I want to come back to", and a theme or a
        # storyline is as collectable as the topic it groups — the topic was collectable and
        # neither grouping was, which made the action set differ by page for no reason a
        # reader could see.
        "storyline",
        "theme",
    ] = Field(description="What is being pinned.")
    ref: str = Field(
        min_length=1,
        description="highlight id / episode slug / feed_id / topic:/person: id / query / url.",
    )
    scope: str | None = Field(
        default=None, description="Search scope ('all'|'mine') for kind=search."
    )
    title: str | None = Field(default=None, description="Optional display title (kind=link).")


class CollectionItem(BaseModel):
    """One resolved collection item (GET /api/app/collections/{id}).

    ``kind`` + ``ref`` are the stored identity; the rest are best-effort display fields from
    the relevant store (dropped/blank when the referent is gone). Search carries ``scope``.
    """

    kind: str = Field(description="highlight|episode|show|search|topic|person|link.")
    ref: str = Field(description="The stored reference (identity with kind).")
    title: str | None = Field(default=None, description="Display title / label.")
    subtitle: str | None = Field(default=None, description="Secondary line (e.g. show name).")
    artwork_url: str | None = Field(default=None, description="Artwork, when applicable.")
    deep_link: str | None = Field(default=None, description="In-app path to open the item.")
    scope: str | None = Field(default=None, description="Search scope, for kind=search.")


class CollectionDetail(BaseModel):
    """A collection with its resolved, typed items (GET /api/app/collections/{id}).

    With ``limit`` (1.0.3) ``items`` is one page and ``total`` / ``kind_counts`` are filled;
    without it every item, and neither field.
    """

    collection: Collection
    items: list[CollectionItem] = Field(default_factory=list)
    total: int | None = Field(
        default=None, exclude_if=_paged_only, description="Paged: matching items, all pages."
    )
    kind_counts: dict[str, int] | None = Field(
        default=None,
        exclude_if=_paged_only,
        description="Paged: the board's items per kind (Play all needs the episode count).",
    )


class AppBoardHolds(BaseModel):
    """What a board holds, by kind (its Brief's first line)."""

    episodes: int = Field(
        default=0, description="Episodes: saved ones plus those of saved moments."
    )
    moments: int = Field(default=0, description="Saved moments (highlights).")
    shows: int = 0
    subjects: int = Field(default=0, description="Topics, people, themes and storylines saved.")
    searches: int = 0
    links: int = 0


class AppBoardSubject(BaseModel):
    """A topic of a board's episodes, with how many of them it is in."""

    id: str
    kind: Literal["topic"] = "topic"
    label: str
    episodes: int = Field(description="How many of the board's episodes it is in.")
    saved: bool = Field(description="Also saved on the board itself.")


class AppBoardSummary(BaseModel):
    """One paragraph on what a board is about, made by the board-summarizer sidecar."""

    text: str
    created_at: int = Field(description="When it was written (unix seconds).")
    stale: bool = Field(description="The board's episodes or saved moments changed since.")


class AppStorylineSummary(BaseModel):
    """One paragraph on what a storyline is about (#2344), written by the board-summarizer
    sidecar for every storyline; read by its page and the top of its Learn path."""

    text: str
    created_at: int = Field(description="When it was written (unix seconds).")
    stale: bool = Field(description="The storyline's episodes or topics changed since.")


class AppBoardVoice(BaseModel):
    """Someone who speaks (host or guest) in a board's episodes: its Top voices."""

    id: str
    name: str
    episodes: int = Field(description="How many of the board's episodes they speak in.")
    image_url: str | None = Field(
        default=None, description="Hosted photo route, when there is one."
    )
    saved: bool = Field(description="Also saved on the board itself.")


class AppBoardPoint(BaseModel):
    """The strongest insight of one of a board's episodes, with where it is said."""

    episode: AppEpisodeSummary
    insight_id: str
    text: str = Field(description="The insight.")
    quote_text: str | None = Field(default=None, description="Its strongest supporting quote.")
    speaker: str | None = None
    start_ms: int | None = Field(default=None, description="Where the quote starts, to hear it.")


class AppBoardThread(BaseModel):
    """A storyline or theme of a board's episodes."""

    id: str = Field(description="Storyline: its anchor topic id (the route param). Theme: tc: id.")
    kind: Literal["storyline", "theme"]
    label: str
    episodes: int = Field(description="How many of the board's episodes are in it.")


class AppBoardBrief(BaseModel):
    """GET /api/app/collections/{id}/brief — a board's Brief.

    Built only from what is saved on the board: a saved show, topic or person is not expanded into
    its episodes. Empty lists on a board with no episodes; the client then shows no Brief.
    """

    board_id: str
    name: str
    holds: AppBoardHolds
    summary: AppBoardSummary | None = Field(
        default=None,
        description="The board's summary, written in the background; null until one is.",
    )
    voices: list[AppBoardVoice] = Field(
        default_factory=list, description="Top voices: who speaks in most of its episodes."
    )
    about: list[AppBoardSubject] = Field(
        default_factory=list, description="Its episodes' topics, most episodes first."
    )
    points: list[AppBoardPoint] = Field(default_factory=list)
    threads: list[AppBoardThread] = Field(default_factory=list)


class CollectionMatch(BaseModel):
    """One of the user's boards that matches a search, and why."""

    collection: Collection
    matched: Literal["name", "item"] = Field(description="Its name matched, or something on it.")
    item_kind: str | None = Field(default=None, description="What on it matched (matched=item).")
    item_label: str | None = Field(default=None, description="That item's title or words.")


class CollectionSearchResponse(BaseModel):
    """GET /api/app/collections/search — the user's boards matching a query, name matches first."""

    items: list[CollectionMatch] = Field(default_factory=list)


# --- The delivery outbox seam (#1415, RFC-110 §2 / ADR-145) — internal, worker-facing ---


class OutboxPendingResponse(BaseModel):
    """GET /internal/outbox/pending — envelopes for the worker to render + deliver."""

    envelopes: list[dict[str, Any]] = Field(default_factory=list)


class OutboxStatusBody(BaseModel):
    """POST /internal/outbox/{id}/status — the worker's terminal report for an envelope."""

    status: Literal["delivered", "bounced", "complaint", "suppressed", "failed"] = Field(
        description="Terminal status. `failed` is always-terminal (dead-letter)."
    )
    detail: str | None = Field(default=None, description="Optional human-readable detail.")


class OutboxStatusResponse(BaseModel):
    """The effective (stored) status after an idempotent write."""

    status: str = Field(description="Stored status; 'unknown' for an unrecognized id.")


class InternalEnrichmentJobBody(BaseModel):
    """POST /internal/jobs/enrichment body (the MCP server's ``reenrich``)."""

    force: bool = Field(default=False, description="Full re-derive, past every staleness gate.")


class InternalReindexJobBody(BaseModel):
    """POST /internal/jobs/reindex body (the MCP server's ``reindex``)."""

    rebuild: bool = Field(default=False, description="Full drop-and-rebuild of the index.")


class InternalJobQueued(BaseModel):
    """The queued job, as the MCP tools return it."""

    job_id: str = Field(description="The job's id in corpus.jobs.")
    status: str = Field(description="Its status: queued, or the job it coalesced with.")
    command_type: str = Field(description="corpus_enrichment or corpus_reindex.")

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "InternalJobQueued":
        """From a job registry record."""
        return cls(
            job_id=str(rec.get("job_id")),
            status=str(rec.get("status")),
            command_type=str(rec.get("command_type")),
        )


class PlaybackPosition(BaseModel):
    """Per-user playback position for one episode."""

    slug: str = Field(description="Episode slug.")
    position_seconds: float = Field(ge=0, description="Saved playback position in seconds.")
    updated_at: int | None = Field(default=None, description="Unix time of the last save.")
    #: True once the listener reached the end. Nothing used to record this, so a finished episode
    #: stayed parked seconds from its end: it sat in "Continue listening" forever, and re-opening it
    #: resumed at end-epsilon and instantly re-triggered auto-advance. Kept as a flag rather than by
    #: clearing the record, so "I finished this" survives.
    finished: bool = Field(default=False, description="The listener reached the end.")


class ListenEventBody(BaseModel):
    """Optional body for POST /api/app/listen/{slug}.

    ``client_ts`` exists for OFFLINE listening (#1924): the app queues listen events recorded with
    no network and flushes them on reconnect. Without it the server stamps arrival, so a week of
    plane listening lands as a single spike on the day the device came back — which would silently
    distort recaps (#1914) and any collaborative signal (#1923).

    It is advisory, never trusted: the route clamps it (see ``app_user_state.clamp_client_ts``), so
    a wrong device clock cannot write into the far past or the future.
    """

    client_ts: int | None = Field(
        default=None,
        description="Unix seconds the listen actually happened, for events queued offline.",
    )


class PlaybackProgressBody(BaseModel):
    """Body for POST /api/app/playback-progress/{slug} (#2266).

    One milestone per request. The client fires each of 25 / 50 / 75 / 95 once per episode, through
    the same offline queue as listen events, so a milestone crossed on a plane is recorded when it
    HAPPENED rather than when the device reconnected.
    """

    #: Constrained to the four the metrics know how to read. A free integer would let a caller
    #: invent 33, which no completion rate or drop-off chart would ever count.
    milestone: Literal[25, 50, 75, 95] = Field(
        description="Percent of the episode reached: 25, 50, 75 or 95."
    )
    #: Advisory and clamped by the route, exactly like ListenEventBody's — see the note there.
    client_ts: int | None = Field(
        default=None,
        description="Unix seconds the milestone was crossed, for events queued offline.",
    )


class PlaybackUpdate(BaseModel):
    """Body for PUT /api/app/playback/{slug}."""

    #: ``allow_inf_nan=False`` is load-bearing, not defensive tidiness. ``ge=0`` is satisfied by
    #: ``inf``, and Python's ``json.loads`` accepts the bare ``Infinity`` token, so an authed user
    #: could store ``inf`` — after which Starlette's ``JSONResponse.render`` (``allow_nan=False``)
    #: raised on every subsequent read, 500ing GET /playback and GET /me/stats (whose
    #: ``listening_seconds`` sums to ``inf``) until that one record happened to be overwritten.
    position_seconds: float = Field(
        ge=0, allow_inf_nan=False, description="Playback position in seconds."
    )
    #: The client decides this: on `ended`, or at the completion threshold. The threshold matters —
    #: skipping the outro is the common way to finish an episode, and `ended` never fires for it.
    finished: bool = Field(default=False, description="The listener reached the end.")
    #: When the position was actually reached, for writes queued offline (#1913/#1924). Advisory
    #: and clamped by the route; absent means "now", which is the online case.
    client_ts: int | None = Field(
        default=None, description="Unix seconds the position was reached, for offline writes."
    )
    #: The listener's UTC offset, so listening time buckets by THEIR day rather than UTC's (#1914).
    #: Sent per save, not stored per account, which is also the right answer for DST and travel: a
    #: save belongs to the day it happened in the offset then in effect. Clamped by the route.
    tz_offset_minutes: int | None = Field(
        default=None,
        description="Minutes east of UTC (e.g. 120 for CEST). Absent means UTC.",
    )


class PlaybackListResponse(BaseModel):
    """All saved playback positions (Home 'Continue listening').

    With ``limit`` (1.0.3) one page of the filtered list, plus ``total``; without it, unchanged.
    """

    items: list[PlaybackPosition] = Field(default_factory=list)
    total: int | None = Field(
        default=None, exclude_if=_paged_only, description="Paged: matching positions, all pages."
    )


class UserPreferencesResponse(BaseModel):
    """USERPREFS-1 — the signed-in user's opinion-state (single free-form JSON object).

    Payload shape is owned by the client (graph lens flags, theme, panel state,
    corpus path, etc.); the server round-trips without interpretation so adding
    a new preference key doesn't require a server release.
    """

    preferences: dict[str, Any] = Field(
        default_factory=dict,
        description="Free-form preference payload — {} when the user has none yet.",
    )


class UserPreferencesPatchResponse(UserPreferencesResponse):
    """PATCH's answer: the merged state, and how many ``ops`` it applied (0 when none were sent).

    A server that predates ops ignores them and answers without this field, which is how a client
    tells it should write the whole key instead.
    """

    ops_applied: int = Field(description="Number of item-level ops applied by this PATCH.")


class PreferenceOp(BaseModel):
    """One item-level edit of a preference key; the server still does not interpret the key.

    - ``push_front``: put ``value`` first in the list at ``key``, dropping any item with the same
      identity, then keep at most ``max`` items.
    - ``remove``: drop the items with ``value``'s identity; an absent key stays absent.
    - ``clear``: set the list to ``[]``.
    - ``set_field``: set ``field`` of the object at ``key`` to ``value``; ``null`` deletes it.
    - ``increment``: add ``by`` to the number at ``key`` (absent counts as 0).

    Identity is the whole value, or with ``match`` the named fields of an object item; with
    ``fold_case`` strings compare trimmed and case-folded. Values compare with their JSON type
    (``true`` is not ``1``). With ``match``, ``value`` must carry every named field, and a stored
    item missing one matches nothing.
    """

    model_config = ConfigDict(extra="forbid")

    op: Literal["push_front", "remove", "clear", "set_field", "increment"]
    key: str = Field(min_length=1, max_length=128)
    value: Any = None
    match: list[str] | None = Field(default=None, max_length=8)
    fold_case: bool = False
    max: int | None = Field(default=None, ge=1, le=1000)
    field: str | None = Field(default=None, min_length=1, max_length=256)
    by: int = Field(default=1, ge=-1_000_000, le=1_000_000)


class UserPreferencesPatch(BaseModel):
    """USERPREFS-1 — shallow-merge patch. Keys with value ``null`` are DELETED.

    Used by PATCH /api/app/preferences so a client toggle only ships the changed
    keys, not the whole payload (avoids last-write-wins races between tabs).
    """

    preferences: dict[str, Any] = Field(
        default_factory=dict,
        description="Object of key → value. `null` value deletes the stored key.",
    )
    #: Item-level edits of list, map and counter keys, applied after ``preferences`` under the same
    #: row lock. Two devices editing one list each send only their own change, so both survive;
    #: sending the whole list made the last device's copy win.
    ops: list[PreferenceOp] = Field(
        default_factory=list,
        max_length=50,
        description="Item-level edits of list, map and counter keys, in order.",
    )


class StatPoint(BaseModel):
    """One day bucket of a listening sparkline."""

    date: str = Field(description="UTC calendar day, ISO 'YYYY-MM-DD'.")
    count: int = Field(ge=0, description="Opens on that day.")


class LearningNowStat(BaseModel):
    """One learning path on now, for stats."""

    subject_id: str
    subject_kind: str
    subject_label: str
    day: int = Field(ge=0, description="The path's day today (1-based, capped at its days).")
    days: int = Field(ge=0, description="Days in the path.")
    done: int = Field(ge=0, description="Days done.")


class MomentsHeardOut(BaseModel):
    """GET /api/app/me/moments-heard?slug= — the episode's moments heard to their end, ever."""

    slug: str
    insight_ids: list[str] = Field(default_factory=list)


class MomentHeard(BaseModel):
    """Body for POST /api/app/me/moments-heard — one short-listen event (operator 2026-10-12)."""

    kind: Literal["clip", "keep"] = Field(
        description="A clip heard to its end, or 'Keep listening' from a clip into its episode."
    )
    slug: str = Field(min_length=1, description="The clip's episode.")
    insight_id: str | None = Field(default=None, description="The clip's insight.")
    seconds: float = Field(default=0, ge=0, le=3600, description="The clip's length heard.")
    subject_id: str | None = Field(default=None, description="The short listen's subject.")
    subject_kind: Literal["topic", "person", "theme", "storyline"] | None = None
    subject_label: str | None = Field(default=None, max_length=300)
    client_ts: int | None = Field(default=None, description="When it happened (advisory).")


class UserStatsResponse(BaseModel):
    """The signed-in user's own listening summary — GET /api/app/me/stats."""

    episodes: int = Field(ge=0, description="Distinct episodes opened / in progress.")
    shows: int = Field(ge=0, description="Distinct shows listened to.")
    listening_seconds: float = Field(
        ge=0, description="Estimated time invested (sum of furthest playback positions)."
    )
    active_days: int = Field(ge=0, description="Distinct days with at least one open.")
    day_streak: int = Field(ge=0, description="Current consecutive-day listening run.")
    daily: list[StatPoint] = Field(default_factory=list, description="Daily opens sparkline.")
    # --- what the user has KEPT, and the review loop over it (operator 2026-09-18) --------------
    # Stats were listening-only, which measured consumption and said nothing about the half of the
    # product that is the user's own writing.
    captures: int = Field(default=0, ge=0, description="Highlights the user has saved.")
    capture_moments: int = Field(default=0, ge=0, description="Of those, marked moments.")
    capture_quotes: int = Field(default=0, ge=0, description="Of those, captured quotes.")
    capture_insights: int = Field(default=0, ge=0, description="Of those, saved insights.")
    captures_last_7_days: int = Field(
        default=0, ge=0, description="Captures made in the last week."
    )
    capture_episodes: int = Field(default=0, ge=0, description="Distinct episodes captured from.")
    notes: int = Field(default=0, ge=0, description="Notes the user has written.")
    captures_reviewed: int = Field(
        default=0,
        ge=0,
        description="Captures that have resurfaced and been answered at least once.",
    )
    reviews_total: int = Field(
        default=0, ge=0, description="Total reviews answered — the ladder's `count` summed."
    )
    captures_muted: int = Field(
        default=0,
        ge=0,
        description="Captures the user stopped resurfacing (kept, never asked again).",
    )
    # --- where captures were made, learning, short listens (operator 2026-10-12) ---------------
    capture_from_episode: int = Field(default=0, ge=0, description="Saved in a full episode.")
    capture_from_moment: int = Field(default=0, ge=0, description="Saved in a short listen.")
    capture_from_learn: int = Field(default=0, ge=0, description="Saved on a learning day.")
    learning_now: list[LearningNowStat] = Field(
        default_factory=list, description="Each path on now: its subject, day and days done."
    )
    learning_days_total: int = Field(default=0, ge=0, description="Learning days done, ever.")
    learning_streak: int = Field(
        default=0, ge=0, description="Current run of days (UTC) with a learning day done."
    )
    paths_finished: int = Field(default=0, ge=0, description="Paths with every day done.")
    paths_left: int = Field(default=0, ge=0, description="Paths left before the end.")
    moments_heard_total: int = Field(
        default=0, ge=0, description="Short-listen clips heard to their end, ever."
    )
    moments_seconds_total: float = Field(default=0, ge=0, description="Their seconds, ever.")


class EpisodeStatsResponse(BaseModel):
    """Cross-user reach for one episode — GET /api/app/episodes/{slug}/stats."""

    slug: str = Field(description="Episode slug.")
    #: NULL below the k-anonymity floor (#1923) — with a handful of users an exact count
    #: re-identifies, and this endpoint is public. Null means "not enough people", never "nobody".
    listeners: int | None = Field(
        default=None, ge=0, description="Distinct people who have opened this episode; null if few."
    )
    opens: int | None = Field(
        default=None, ge=0, description="Total opens across everyone; null below the floor."
    )
    insights: int = Field(ge=0, description="Grounded insights available for the episode.")
    daily: list[StatPoint] = Field(default_factory=list, description="Daily opens sparkline.")


class AppPodcastItem(BaseModel):
    """One show in the user's library (Home 'Your shows')."""

    feed_id: str = Field(description="Feed id.")
    audience: Optional[Literal["public", "review"]] = Field(
        default=None, description=AUDIENCE_FIELD_DESCRIPTION
    )
    title: str | None = Field(default=None, description="Show display title.")
    artwork_url: str | None = Field(
        default=None, description="Preferred (local) show artwork, thumb size."
    )
    image_url: str | None = Field(default=None, description="Remote feed image URL — fallback.")
    description: str | None = Field(default=None, description="Show description/blurb when known.")
    category: str | None = Field(default=None, description="Podcast category/genre if known.")
    episode_count: int = Field(ge=0, default=0, description="Episodes available for this show.")
    has_video: bool = Field(
        default=False,
        description="Whether any episode's feed item lists a video beside its audio (PRD-049 FR1).",
    )
    authors: list[str] = Field(
        default_factory=list,
        description="Feed-level author/host names from the RSS channel (#2043); empty when absent.",
    )
    language: str | None = Field(
        default=None,
        description=(
            "Feed language as a normalized primary subtag ('en'), or null. VALUE CHANGE in "
            "#2176: this previously served the stored tag verbatim, which is 'en-us' for every "
            "episode in app-validation-corpus/v3."
        ),
    )
    last_updated: str | None = Field(
        default=None, description="Feed lastBuildDate / Atom updated (ISO) if known."
    )
    licence_summary: str | None = Field(
        default=None,
        description=(
            "One line for the show page (#2325): a recognised licence's name, else the "
            "publisher's own notice shortened, else 'No licence declared'. A notice that names "
            "no holder ends ' · Published by ' and the feed's itunes:author, labelled as the "
            "publisher, never as the holder (batch 3 item 8), when the caller passes it. Null "
            "when the feed was not checked. The full text is "
            "GET /api/app/podcasts/{feed_id}/licence."
        ),
    )


class AppLicenceVersion(BaseModel):
    """A set of declarations the feed carried, and when it was read with them."""

    status: str
    declarations: list[LicenceDeclaration] = Field(default_factory=list)
    first_read: str | None = None
    last_read: str | None = None


class AppPodcastLicenceResponse(BaseModel):
    """GET /api/app/podcasts/{feed_id}/licence: everything the publisher declares (#2325).

    Verbatim, by level and asset scope, with the documents it links for review and any
    conflicts. Evidence of what was declared, not a licence grant to anyone.
    """

    feed_id: str
    title: str | None = None
    summary: str | None = Field(default=None, description="The same line as the show page.")
    status: str = Field(
        description="declared | no_explicit_licence_found | not_checked (no record yet)."
    )
    licence: LicenceRecord | None = Field(
        default=None, description="The newest record: the show's declarations now."
    )
    history: list[AppLicenceVersion] = Field(
        default_factory=list,
        description="Every distinct set of declarations seen across episodes, newest first.",
    )


class AppEpisodeLicenceResponse(BaseModel):
    """GET /api/app/episodes/{slug}/licence: what this episode declares and what its show
    declared when the episode was ingested (#2325). A record, not a licence grant."""

    slug: str
    title: str
    feed_id: str
    show_title: str | None = None
    summary: str | None = Field(default=None, description="The episode's line, as in About.")
    scope: Literal["episode", "show"] | None = None
    episode: LicenceRecord | None = Field(
        default=None,
        description="The episode's OWN declarations (podcast:license, creativeCommons:license, "
        "show-note notices); status no_explicit_licence_found when it declares nothing itself.",
    )
    show: LicenceRecord | None = Field(
        default=None, description="The show's declarations as read with this episode."
    )


class AppPodcastsResponse(BaseModel):
    """Response for GET /api/app/podcasts — distinct shows in the corpus.

    With ``limit`` (1.0.3) one filtered, sorted page plus ``total`` and ``categories``; without it
    every show, and neither field.
    """

    items: list[AppPodcastItem] = Field(default_factory=list)
    total: int | None = Field(
        default=None, exclude_if=_paged_only, description="Paged: matching shows, all pages."
    )
    categories: list[str] | None = Field(
        default=None,
        exclude_if=_paged_only,
        description="Paged: every category in the catalogue (the filter's options), A-Z.",
    )
    languages: list[str] | None = Field(
        default=None,
        exclude_if=_paged_only,
        description=(
            "Paged: every show language in the catalogue as a primary code (`en`, `es`), A-Z — "
            "the language filter's options; the app offers the filter only with two or more."
        ),
    )


class QueueResponse(BaseModel):
    """The user's play queue (ordered episode slugs)."""

    items: list[str] = Field(default_factory=list)


class QueueUpdate(BaseModel):
    """Body for PUT /api/app/queue."""

    items: list[str] = Field(
        default_factory=list,
        max_length=_MAX_QUEUE_ITEMS,
        description="Ordered episode slugs.",
    )


class RecapEpisode(BaseModel):
    """One episode in a recap's top list."""

    slug: str = Field(description="Episode slug.")
    starts: int = Field(description="Times started inside the window.")


class RecapTheme(BaseModel):
    """A topic or person that recurred across the window's episodes."""

    token: str = Field(description="Interest token (kind:id) — the same one ranking uses.")
    label: str = Field(description="Display label.")
    episodes: int = Field(description="Episodes in the window this appeared in.")
    #: Change against the PREVIOUS window of the same length. What turns a flat list into a story:
    #: the same three labels every week say nothing, "up two" says what changed. Zero when there is
    #: nothing to compare against (history predating the exposure log).
    delta: int = Field(default=0, description="Episodes vs the previous window.")
    #: Separate from a positive delta on purpose — arriving from nothing reads differently from
    #: growing, and a UI wants to say "new" rather than "+3".
    is_new: bool = Field(default=False, description="Absent from the previous window entirely.")


class RecapStrongEpisode(BaseModel):
    """An episode ranked by engagement strength, not by play count."""

    slug: str = Field(description="Episode slug.")
    strength: float = Field(description="Heard-fraction, captures, favourites and relistens.")


class RecapLine(BaseModel):
    """A verbatim line the listener saved — the one part of a recap that is an artifact."""

    quote_text: str = Field(description="What they kept.")
    translated_from: str | None = Field(
        default=None, description="Source language when the line is a machine translation."
    )
    episode_slug: str | None = Field(default=None)
    start_ms: int | None = Field(default=None, description="Anchor, so it can open AT the moment.")
    created_at: int = Field(description="Unix seconds saved.")


class RecapSubject(BaseModel):
    """A subject of the window, across episodes, short listens and learning days."""

    id: str
    kind: Literal["topic", "person", "theme", "storyline"]
    label: str
    episodes: int = Field(default=0, description="Episodes heard that were about it.")
    moments: int = Field(default=0, description="Short-listen clips heard on it.")
    learning_days: int = Field(default=0, description="Learning days done on it.")
    delta: int = Field(default=0, description="Change against the previous window.")
    is_new: bool = Field(default=False, description="Absent from the previous window.")


class RecapResponse(BaseModel):
    """A listening recap for one window (GET /api/app/me/recap).

    The ``days_recorded`` / ``coverage_from`` pair is not decoration. Listening time has only been
    recorded since #1914 Phase 0, so a "year" asked for today covers weeks — a client that renders
    the total without saying so is stating something untrue. See ``app_recap``.
    """

    window: str = Field(description="week | month | year.")
    from_day: str = Field(description="First local day in the window (YYYY-MM-DD).")
    to_day: str = Field(description="Last local day in the window (the listener's today).")
    listening_seconds: float = Field(description="Time actually accrued in the window.")
    by_day: dict[str, float] = Field(
        default_factory=dict, description="Seconds per local day; every day in the window present."
    )
    episodes_started: int = Field(description="Episode starts logged in the window.")
    distinct_episodes: int = Field(description="Distinct episodes started in the window.")
    top_episodes: list[RecapEpisode] = Field(default_factory=list)
    episodes_finished: int = Field(description="Episodes finished inside the window.")
    topics: list[RecapTheme] = Field(default_factory=list, description="What kept coming up.")
    people: list[RecapTheme] = Field(default_factory=list, description="Who kept coming up.")
    top_by_strength: list[RecapStrongEpisode] = Field(
        default_factory=list, description="Episodes ranked by engagement, not plays."
    )
    best_line: RecapLine | None = Field(
        default=None, description="The most substantial line saved in the window."
    )
    days_recorded: int = Field(description="Days in the window we have any recording for.")
    days_in_window: int = Field(description="Length of the window in days.")
    coverage_from: str | None = Field(
        default=None, description="Earliest recorded day inside the window, if any."
    )
    first_listened_at: int | None = Field(
        default=None, description="Unix seconds of the earliest listening we ever recorded."
    )
    # --- beside the listening (operator 2026-10-12) --------------------------------------------
    distinct_shows: int = Field(default=0, description="Shows of the episodes started.")
    moments_heard: int = Field(default=0, description="Short-listen clips heard to their end.")
    moments_seconds: float = Field(
        default=0, description="Their seconds; not part of listening_seconds."
    )
    moments_by_day: dict[str, float] = Field(
        default_factory=dict, description="Short-listen seconds per local day."
    )
    learning_days: int = Field(default=0, description="Learning days done in the window.")
    moment_episodes: int = Field(default=0, description="Episodes heard as moments.")
    moment_to_full: int = Field(default=0, description="Of those, then played in full.")
    subjects: list[RecapSubject] = Field(
        default_factory=list,
        description="What the window was about, across episodes, short listens and learning.",
    )


class QueueItemAdd(BaseModel):
    """Body for POST /api/app/queue/items.

    ITEM-level, unlike ``QueueUpdate``, and that is the whole point: replacing the list means a
    write made offline replays as last-writer-wins over whatever another device did meanwhile, so
    the client had to refuse it (#1925). Adding one slug is idempotent — already queued is the same
    end state — which makes it safe to sit in the outbox and be replayed.
    """

    slug: str = Field(min_length=1, description="Episode slug to queue.")
    after: str | None = Field(
        default=None,
        description=(
            "Insert directly after this slug ('play next'). Appends when null, and when the "
            "anchor is no longer in the queue the item goes to the FRONT — the user asked for it "
            "next, and the closest honest answer to 'after something that is gone' is 'now'."
        ),
    )


class LibraryItem(BaseModel):
    """A subscribed podcast in the user's library."""

    feed_id: str = Field(description="Feed id.")
    feed_url: str | None = Field(default=None, description="RSS feed URL.")
    title: str | None = Field(default=None, description="Show title.")
    added_at: int | None = Field(default=None, description="Unix time subscribed.")
    audience: Optional[Literal["public", "review"]] = Field(
        default=None, description=AUDIENCE_FIELD_DESCRIPTION
    )


class LibraryAdd(BaseModel):
    """Body for POST /api/app/library."""

    feed_id: str = Field(description="Feed id to subscribe.")
    feed_url: str | None = Field(default=None, description="RSS feed URL.")
    title: str | None = Field(default=None, description="Show title.")


class LibraryResponse(BaseModel):
    """The user's library (subscribed podcasts)."""

    items: list[LibraryItem] = Field(default_factory=list)


class ArtifactItem(BaseModel):
    """One GI, KG, or bridge artifact file under a corpus directory."""

    name: str = Field(description="File name (basename).")
    relative_path: str = Field(description="Path relative to the listed corpus root (POSIX).")
    kind: Literal["gi", "kg", "bridge"] = Field(description="Artifact kind.")
    size_bytes: int = Field(
        ge=0, description="File size in bytes; 0 served from rows, where there is no file."
    )
    mtime_utc: str = Field(
        description="Last modification time (UTC ISO-8601 with Z suffix).",
    )
    publish_date: str = Field(
        description="Episode calendar date (YYYY-MM-DD) from metadata when present; "
        "otherwise UTC calendar date derived from this file's mtime (ingested surrogate).",
    )
    content_type: Optional[str] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The item's content type; omitted for a podcast episode.",
    )


class ArtifactListResponse(BaseModel):
    """Response for GET /api/artifacts."""

    path: str = Field(description="Resolved absolute corpus root path.")
    artifacts: list[ArtifactItem] = Field(default_factory=list)
    hints: list[str] = Field(
        default_factory=list,
        description="UX hints (e.g. multi-feed corpus root vs feed subtree for search).",
    )


class CorpusProducedBy(BaseModel):
    """Corpus stamp from ``corpus_manifest.json`` ``produced_by`` (GitHub #796)."""

    code_version: str = Field(description="Semver of podcast_scraper that produced the corpus.")
    git_sha: str = Field(description="Short git commit SHA from the producing pipeline run.")
    produced_at: str = Field(description="UTC ISO-8601 timestamp when the stamp was written.")


class ContentTypeInfo(BaseModel):
    """One registered content type the corpus holds, for Studio's labels and filters."""

    name: str
    label: str
    card_kind: str = ""
    catalogued: bool = Field(description="Studio lists its items.")
    searchable: bool = Field(description="Its items are search hits.")


class HealthResponse(BaseModel):
    """Response for GET /api/health."""

    status: Literal["ok", "degraded"] = "ok"
    auth_ready: bool = Field(
        default=True,
        description=(
            "False when platform auth cannot work at all — no ``APP_SESSION_SECRET`` or no "
            "user-store directory. Health previously reported only LIVENESS, so a server that "
            "lost its signing secret across a reboot kept answering 200 while every authed route "
            "failed (incident 2026-09-16). Clients read this to enter a degraded/offline mode "
            "instead of concluding that every user had been signed out."
        ),
    )
    auth_providers: list[str] = Field(
        default_factory=list,
        description=(
            "Names of the sign-in providers this deployment has configured, primary first (e.g. "
            "``['google', 'apple']``) (#2275). The client shows a provider's button only when it "
            "is listed, so a half-configured Apple setup never offers a button that 503s."
        ),
    )
    auth_epoch: str | None = Field(
        default=None,
        description=(
            "Stable, NON-SECRET fingerprint of the session signing key — "
            "``HMAC-SHA256(secret, 'auth-epoch')`` truncated, so it cannot be reversed into the "
            "secret and is safe on an unauthenticated endpoint. It changes if and only if the "
            "signing key changes, which is precisely when every previously-issued token becomes "
            "unverifiable AT ONCE for a server-side reason. A client that remembers the last epoch "
            "it saw can tell 'my own session expired' from 'this server rotated its keys and "
            "invalidated everybody', and so can re-authenticate deliberately instead of concluding "
            "the user signed out and discarding their cached library. None when auth is not "
            "configured."
        ),
    )
    code_version: str = Field(
        default="",
        description="Running server package version (``podcast_scraper.__version__``).",
    )
    graph_api: bool = Field(
        default=False,
        description=(
            "True when this server mounts the graph API (``/api/graph/*``, ADR-183 decision 11)."
        ),
    )
    corpus_revision: int | None = Field(
        default=None,
        description=(
            "The corpus database's revision, which every committed corpus write moves (ADR-183 "
            "decision 4): a client holding a graph slice of another revision marks it stale. None "
            "without a corpus database. Read at most every 2 s."
        ),
    )
    player_version: str | None = Field(
        default=None,
        description=(
            "The CURRENT released player-app version (learning-player package), on the SAME scale "
            "as the client's baked ``__APP_VERSION__`` — distinct from ``code_version`` (backend). "
            "Set by the player deploy (``APP_PLAYER_VERSION``); None when unset, so the client "
            "skips the update check rather than compare mismatched scales (wave-I.6)."
        ),
    )
    app_versions: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "The released version of every client app the server knows, keyed by app id "
            "(``player``, later ``news``): the admin's runtime override when set, else the "
            "deploy default. ``player_version`` repeats the player's entry for installed builds."
        ),
    )
    min_supported_corpus_code_version: str = Field(
        default="",
        description="Minimum ``produced_by.code_version`` the server supports without warning.",
    )
    corpus_produced_by: CorpusProducedBy | None = Field(
        default=None,
        description="Stamp from default corpus manifest when ``output_dir`` is configured.",
    )
    corpus_code_version: str | None = Field(
        default=None,
        description="Effective corpus semver (from ``produced_by`` or legacy ``tool_version``).",
    )
    corpus_version_warning: str | None = Field(
        default=None,
        description="Non-fatal mismatch between on-disk corpus and server expectations.",
    )
    artifacts_api: bool = Field(
        default=True,
        description="True when GET /api/artifacts (GI/KG list + load for graph) is mounted.",
    )
    search_api: bool = Field(
        default=True,
        description="True when GET /api/search (semantic search) is mounted.",
    )
    explore_api: bool = Field(
        default=True,
        description="True when GET /api/explore (graph neighborhood) is mounted.",
    )
    index_routes_api: bool = Field(
        default=True,
        description="True when /api/index/stats and /api/index/rebuild are mounted.",
    )
    corpus_metrics_api: bool = Field(
        default=True,
        description=(
            "True when GET /api/corpus/stats, manifest, run-summary, " "runs/summary are mounted."
        ),
    )
    corpus_coverage_api: bool = Field(
        default=True,
        description="True when GET /api/corpus/coverage (GI/KG presence by month/feed) is mounted.",
    )
    corpus_library_api: bool = Field(
        default=True,
        description="True when GET /api/corpus/* catalog routes are mounted.",
    )
    corpus_digest_api: bool = Field(
        default=True,
        description=(
            "True when GET /api/corpus/digest is mounted. "
            "Omit or false on older server builds without digest."
        ),
    )
    corpus_binary_api: bool = Field(
        default=True,
        description="True when GET /api/corpus/binary is mounted (local artwork, corpus library).",
    )
    cil_queries_api: bool = Field(
        default=True,
        description="True when cross-layer CIL query routes are mounted (GitHub #527).",
    )
    corpus_persons_api: bool = Field(
        default=True,
        description="True when GET /api/corpus/persons/top (dashboard top voices) is mounted.",
    )
    content_types: Optional[List[str]] = Field(
        default=None,
        description=(
            "Content types the served corpus holds items of: ``podcast_episode``, plus "
            "``news_article`` when it holds a news item some surface may show (RFC-134 §10). "
            "Absent on older servers: podcasts only."
        ),
    )
    content_type_info: Optional[List[ContentTypeInfo]] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The registered types the corpus holds, when it holds one an extension "
        "registers; omitted otherwise.",
    )
    artifact_kinds: Optional[List[str]] = Field(
        default=None,
        description=(
            "Per-episode artifact kinds this server writes and serves (``kg``, plus ``gi`` and "
            "``bridge`` with the insight stage). Absent on older servers: assume all three."
        ),
    )
    feeds_api: bool = Field(
        default=False,
        description=(
            "True when GET/PUT /api/feeds is mounted " "(``feeds.spec.yaml`` under corpus root)."
        ),
    )
    operator_config_api: bool = Field(
        default=False,
        description="True when GET/PUT /api/operator-config is mounted (non-secret YAML only).",
    )
    jobs_api: bool = Field(
        default=False,
        description="True when POST/GET /api/jobs and related pipeline job routes are mounted.",
    )


class VersionApi(BaseModel):
    """The running API image's build."""

    version: str = Field(description="Package version (``podcast_scraper.__version__``).")
    git_sha: str | None = Field(default=None, description="Commit the image was built from.")
    built_at: str | None = Field(default=None, description="UTC build time of the image.")


class VersionDatabase(BaseModel):
    """Database facts. Signed-out callers get ``configured`` and ``schema_at_head`` only."""

    configured: bool = Field(description="False when this process has no database URL.")
    schema_at_head: bool | None = Field(
        default=None, description="Whether the plane's schema is at the shipped head revision."
    )
    plane: str | None = Field(
        default=None, description="Admin only: the schema this process serves."
    )
    current_revision: str | None = Field(default=None, description="Admin only: applied revision.")
    head_revision: str | None = Field(default=None, description="Admin only: shipped head.")
    server_version: str | None = Field(default=None, description="Admin only: Postgres version.")


class VersionCorpus(BaseModel):
    """The corpus format the server found, as ``GET /api/health`` reports it."""

    code_version: str | None = Field(default=None, description="Effective corpus semver.")
    produced_by: CorpusProducedBy | None = Field(default=None, description="Manifest stamp.")


class VersionResponse(BaseModel):
    """Response for GET /api/version (also served at /api/app/version for the player edge)."""

    release: str | None = Field(
        default=None, description="The infra release id (``CL_RELEASE``); null when unset."
    )
    image_release: str | None = Field(
        default=None, description="The public image ref (``PODCAST_RELEASE``); null when unset."
    )
    api: VersionApi
    database: VersionDatabase
    corpus: VersionCorpus
    modules: list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Admin only: every installed extension as ``{name, version, git_sha, ...refs}``, from "
            "its ``version_info`` hook."
        ),
    )


class FeedContentTypeOption(BaseModel):
    """A registered content type a feed entry may name (ADR-177), with its default transport."""

    name: str
    default_transport: str
    source_kind: str = ""


class FeedsListResponse(BaseModel):
    """Response for GET/PUT /api/feeds (structured ``{ feeds: [...] }`` on disk)."""

    content_types: list[FeedContentTypeOption] = Field(
        default_factory=list,
        description=(
            "Content types this server registers (podcast built in; others from installed "
            "extensions), for a feed entry's content_type. Absent on older servers: podcast only."
        ),
    )
    transports: list[str] = Field(
        default_factory=list,
        description="Transports this server registers, for a feed entry's transport.",
    )

    path: str = Field(description="Resolved absolute corpus root path.")
    file_relpath: str = Field(description="Feeds spec file relative to corpus root (POSIX).")
    feeds: list[str | dict[str, Any]] = Field(
        default_factory=list,
        description="Feed entries in file order (URL strings or objects with url + overrides).",
    )


class FeedsPutBody(BaseModel):
    """Body for PUT /api/feeds."""

    feeds: list[str | dict[str, Any]] = Field(
        default_factory=list,
        description="Feed entries to persist (deduped by url, first-seen order kept).",
    )


class OperatorConfigGetResponse(BaseModel):
    """Response for GET/PUT /api/operator-config."""

    corpus_path: str = Field(description="Resolved corpus root from the path query parameter.")
    operator_config_path: str = Field(
        description="Absolute path of the operator YAML file on disk."
    )
    content: str = Field(
        description=(
            "Full file contents (UTF-8). GET may copy a packaged overrides-only starter "
            "when the file was missing or whitespace-only; ``profile:`` is chosen in the "
            "viewer (or CLI ``--profile``), not seeded into that starter."
        )
    )
    available_profiles: list[str] = Field(
        default_factory=list,
        description=(
            "Sorted packaged preset names (no .yaml) unioned from cwd and repo "
            "config/profiles/ (same roots as Config profile load); excludes *.example.yaml."
        ),
    )
    default_profile: str | None = Field(
        default=None,
        description=(
            "Preferred profile when the corpus has no ``profile:`` saved yet. Sourced "
            "from the ``PODCAST_DEFAULT_PROFILE`` env var; the viewer preselects this "
            "in the operator dropdown. ``null`` when unset (dev / CI default — no "
            "preselection, dropdown opens with 'None'). Always one of "
            "``available_profiles`` or ``null`` (validated server-side)."
        ),
    )


class OperatorConfigPutBody(BaseModel):
    """Body for PUT /api/operator-config."""

    content: str = Field(default="", description="Full YAML file contents (UTF-8).")


class PackagedProfile(BaseModel):
    """One packaged pipeline profile and its YAML body."""

    name: str = Field(description="Profile name (no .yaml).")
    content: str = Field(description="Raw profile YAML (providers / models / rationale).")


class OperatorProfilesResponse(BaseModel):
    """Response for GET /api/operator-config/profiles — packaged profiles + bodies."""

    profiles: list[PackagedProfile] = Field(
        default_factory=list,
        description="Packaged profiles (same allowlist as available_profiles) with content.",
    )


class PipelineJobRecord(BaseModel):
    """One row from the JSONL job registry (GET list/detail, cancel response)."""

    model_config = ConfigDict(extra="ignore")

    job_id: str
    command_type: str = Field(default="full_incremental_pipeline")
    status: str
    created_at: str
    started_at: str | None = None
    ended_at: str | None = None
    pid: int | None = None
    argv_summary: str = ""
    exit_code: int | None = None
    log_relpath: str = ""
    error_reason: str | None = None
    cancel_requested: bool = False
    queue_position: int | None = Field(
        default=None,
        description="1-based position among queued jobs for this corpus (omit when not queued).",
    )


class PipelineJobAccepted(BaseModel):
    """Response for POST /api/jobs (202 Accepted)."""

    job_id: str
    status: str
    corpus_path: str
    queue_position: int | None = None


class PipelineJobsListResponse(BaseModel):
    """Response for GET /api/jobs."""

    path: str
    jobs: list[PipelineJobRecord] = Field(default_factory=list)


class PipelineJobsStopResponse(BaseModel):
    """Response for POST /api/jobs/stop — the #1785 emergency brake.

    ``survivors`` is the load-bearing field: a stop that assumes success is the 2026-08-18
    incident with fewer keystrokes. Empty + ``all_stopped=True`` only after re-checking.
    """

    path: str
    queue_paused: bool
    stopped: list[PipelineJobRecord] = Field(default_factory=list)
    survivors: list[PipelineJobRecord] = Field(default_factory=list)
    all_stopped: bool
    verified_after_seconds: float = Field(ge=0)


class PipelineQueueResumeResponse(BaseModel):
    """Response for POST /api/jobs/resume — releases the hold the stop endpoint set."""

    path: str
    queue_paused: bool


class ScheduledJobItem(BaseModel):
    """One scheduled feed-sweep entry (#708)."""

    name: str
    cron: str
    enabled: bool
    kind: str = Field(
        default="pipeline",
        description="Job fired on the schedule: ``pipeline`` (ingestion) or ``enrichment``.",
    )
    next_run_at: str | None = Field(
        default=None,
        description=(
            "Next scheduled fire time (UTC ISO-8601). ``null`` when the job is "
            "disabled, the cron expression is invalid, or the scheduler hasn't "
            "started yet."
        ),
    )


class ScheduledJobsListResponse(BaseModel):
    """Response for GET /api/scheduled-jobs."""

    path: str
    scheduler_running: bool
    timezone: str
    jobs: list[ScheduledJobItem] = Field(default_factory=list)


class PipelineJobLogTailResponse(BaseModel):
    """Tail of a job subprocess log (UTF-8) for dashboard previews."""

    text: str = ""
    truncated: bool = Field(
        default=False,
        description=(
            "True when the file was larger than ``max_bytes`` and leading bytes were skipped."
        ),
    )


class PipelineJobReconcileResponse(BaseModel):
    """Response for POST /api/jobs/reconcile."""

    path: str
    updated: int = Field(ge=0)
    details: list[str] = Field(default_factory=list)


class IndexStatsBody(BaseModel):
    """Vector index aggregate stats (mirrors ``IndexStats`` dataclass)."""

    total_vectors: int = Field(ge=0)
    doc_type_counts: dict[str, int] = Field(default_factory=dict)
    feeds_indexed: list[str] = Field(default_factory=list)
    embedding_model: str = ""
    embedding_dim: int = Field(ge=0)
    last_updated: str = ""
    index_size_bytes: int = Field(ge=0)


class IndexStatsEnvelope(BaseModel):
    """Response for GET /api/index/stats — always 200 when the request is valid."""

    available: bool
    reason: str | None = Field(
        default=None,
        description="When ``available`` is false: no_corpus_path, no_index, load_failed, …",
    )
    index_path: str | None = None
    stats: IndexStatsBody | None = None
    reindex_recommended: bool = Field(
        default=False,
        description="Heuristic: artifacts newer than index, or search missing but metadata exists.",
    )
    reindex_reasons: list[str] = Field(
        default_factory=list,
        description="Stable reason codes (GitHub #507), e.g. artifacts_newer_than_index.",
    )
    artifact_newest_mtime: str | None = Field(
        default=None,
        description="Newest UTC ISO timestamp among index-relevant corpus files, if any.",
    )
    search_root_hints: list[str] = Field(
        default_factory=list,
        description="Same hints as GET /api/artifacts for multi-feed search root (may be empty).",
    )
    rebuild_in_progress: bool = Field(
        default=False,
        description="True while POST /api/index/rebuild is running for this corpus.",
    )
    rebuild_last_error: str | None = Field(
        default=None,
        description="Last background rebuild error message, if any.",
    )


class IndexTimeseriesMonth(BaseModel):
    """One month bucket of indexed documents, keyed by doc_type."""

    month: str = Field(description="Publish month, YYYY-MM.")
    doc_types: dict[str, int] = Field(default_factory=dict)


class IndexTimeseriesResponse(BaseModel):
    """Response for GET /api/index/timeseries — indexed docs by publish month × doc_type."""

    available: bool = True
    by_month: list[IndexTimeseriesMonth] = Field(default_factory=list)
    doc_types: list[str] = Field(
        default_factory=list,
        description="All doc_type keys present across buckets, sorted (stable series order).",
    )


class IndexRebuildAccepted(BaseModel):
    """Response for POST /api/index/rebuild (202 Accepted)."""

    accepted: bool = True
    corpus_path: str = Field(description="Resolved corpus root that was queued.")
    rebuild: bool = Field(description="Whether a full rebuild was requested.")


class SearchHitModel(BaseModel):
    """One semantic search hit (enriched metadata + optional quote stack).

    A news hit (``content_type: news_article``, RFC-134 §9) is one per item: ``doc_id`` is the
    item id, ``source_tier`` is ``news``, ``text`` is empty (the matched chunk is never served,
    ADR-179) and ``news_item`` carries what a surface may show."""

    doc_id: str
    score: float
    content_type: str = "podcast_episode"
    news_item: Optional["NewsItem"] = None
    written_item: Optional["WrittenItem"] = Field(
        default=None,
        description=(
            "A hit of a registered written type (#2835): the item as a surface may show it, "
            "built from its served row at read time. Like a news hit, one per item, with no text."
        ),
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    text: str = ""
    source_tier: str = Field(
        default="aux",
        description=(
            "Retrieval tier for this hit (PRD-033 FR1.1): 'insight' (synthesized), "
            "'segment' (raw transcript), or 'aux' (kg_entity/kg_topic/quote/summary). "
            "Derived from metadata.doc_type; stable across all retrieval paths."
        ),
    )
    date_unverified: bool | None = Field(
        default=None,
        description=(
            "Insight hits only (batch 4 item A6): true when the year in the insight could not "
            "be matched to what its supporting quotes say, false otherwise; null on other hits. "
            "A lifted insight carries the same field in lifted.insight."
        ),
    )
    supporting_quotes: list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Insight hits only: optional supporting quote rows from indexer enrichment. "
            "Each entry may include speaker_id / speaker_name mirroring .gi.json; both are "
            "often null or absent when transcript segments lack diarization labels (GitHub #541)."
        ),
    )
    lifted: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Transcript hits only: chunk-to-Insight lift when GI offsets and bridge "
            "align (#528). Shape is loosely typed; typical keys include insight, speaker, "
            "topic, and quote (e.g. timestamp_start_ms / timestamp_end_ms). Speaker display "
            "and quote speaker fields follow the same .gi.json / segment rules as #541."
        ),
    )


class CorpusSearchLiftStatsModel(BaseModel):
    """Lift counters for the returned ``results`` page (after ``top_k`` slice)."""

    transcript_hits_returned: int = Field(
        default=0,
        ge=0,
        description="Rows in this response with metadata.doc_type == transcript.",
    )
    lift_applied: int = Field(
        default=0,
        ge=0,
        description="Rows in this response with a non-null ``lifted`` object.",
    )


class SearchClusterGroupModel(BaseModel):
    """One aggregated cluster produced by the ``operator=cluster`` server pass.

    Search v3 §S4b (RFC-107 §7.4). The Python-side aggregation runs AFTER
    ``rrf_fuse`` returns — no new native combine site (#1205 SIGSEGV class).
    Emitted only when ``operator=cluster`` was requested; when a hit does
    not resolve to any topic-cluster / theme-cluster / topic anchor it is
    dropped into the "ungrouped" bucket surfaced with ``cluster_id=null``
    so the caller can render an "other" pane.
    """

    cluster_id: str | None = Field(
        default=None,
        description=(
            "Cluster identifier — topic_cluster compound id (``tc:…``) when the group "
            "is a theme, storyline compound id (``thc:…``) when the group "
            "is a storyline, a bare ``topic:…`` id when the group is a single "
            "topic (fallback), or null for the ungrouped bucket."
        ),
    )
    cluster_kind: str = Field(
        description=(
            "``topic_cluster`` / ``storyline`` / ``topic`` / ``ungrouped`` — which "
            "aggregation surface produced the group. Callers may filter or badge "
            "clusters by kind (e.g. render a 'Theme' chip on theme-cluster groups)."
        ),
    )
    label: str = Field(
        description="Human-readable label for the cluster (anchor topic label, theme label, etc.).",
    )
    size: int = Field(
        ge=0,
        description="Number of hits assigned to this cluster.",
    )
    hit_indices: list[int] = Field(
        default_factory=list,
        description=(
            "Indices into ``results`` of the hits belonging to this cluster, in the "
            "order they appear in ``results`` (the client renders the group by "
            "collecting those hits, without re-sorting)."
        ),
    )


class SearchConsensusPairModel(BaseModel):
    """One cross-Person corroboration pair from ``operator=consensus``.

    Sourced from the shipped ``enrichments/topic_consensus.json`` — the enricher
    hit precision ~0.91 on prod-v2. Server filters the pair list to the topics
    surfaced in the current hit page (or those most-referenced when no
    ``kg_topic`` hits are present) so the caller renders "for the topics in
    this result set, here are corroborating cross-speaker insights".
    """

    topic_id: str = Field(description="Topic node id the pair is about (``topic:…``).")
    topic_label: str | None = Field(
        default=None,
        description="Topic display label (from the merged KG when resolvable; null otherwise).",
    )
    person_a_id: str = Field(description="First speaker Person id (``person:…``).")
    person_a_label: str | None = Field(
        default=None,
        description="First speaker display name (from GI/KG rosters when resolvable).",
    )
    person_b_id: str = Field(description="Second speaker Person id (``person:…``).")
    person_b_label: str | None = Field(
        default=None,
        description="Second speaker display name (from GI/KG rosters when resolvable).",
    )
    insight_a_id: str = Field(description="First insight id supporting corroboration.")
    insight_b_id: str = Field(description="Second insight id supporting corroboration.")
    insight_a_text: str = Field(
        default="",
        description="Text of insight_a (from the enricher's serialized pair).",
    )
    insight_b_text: str = Field(
        default="",
        description="Text of insight_b (from the enricher's serialized pair).",
    )
    contradiction_score: float = Field(
        description="NLI contradiction score (0-1); lower ⇒ stronger agreement.",
    )
    cosine_similarity: float | None = Field(
        default=None,
        description=(
            "Embedding cosine similarity of insight_a vs insight_b (0-1); "
            "higher ⇒ same-question."
        ),
    )


class SearchCategoryModel(BaseModel):
    """One kind of result in the player's search (insights, transcript, …) and its paging."""

    id: str
    returned: int
    has_more: bool


class CorpusSearchApiResponse(BaseModel):
    """Response for GET /api/search."""

    query: str
    results: list[SearchHitModel] = Field(default_factory=list)
    error: str | None = None
    detail: str | None = None
    query_type: str | None = Field(
        default=None,
        description=(
            "Detected query intent (PRD-033 FR1.4): entity_lookup / raw_evidence / "
            "temporal_tracking / cross_show_synthesis / semantic. From the rules router "
            "(RFC-090 §3.6); null on error responses."
        ),
    )
    lift_stats: CorpusSearchLiftStatsModel | None = Field(
        default=None,
        description="Transcript lift coverage for this response page (#528).",
    )
    operator: str | None = Field(
        default=None,
        description=(
            "The result-set operator applied (``cluster`` / ``consensus``); null when the "
            "endpoint returned the plain top-k page. Additive Search v3 §S4b surface — "
            "response shape stays backward-compatible when no operator is requested."
        ),
    )
    clusters: list[SearchClusterGroupModel] | None = Field(
        default=None,
        description=(
            "Populated only when ``operator=cluster``: aggregated cluster groups over the "
            "returned ``results`` page (Python-side after ``rrf_fuse``; no LanceDB "
            "native combine). Ordered by descending group size."
        ),
    )
    consensus_pairs: list[SearchConsensusPairModel] | None = Field(
        default=None,
        description=(
            "Populated only when ``operator=consensus``: cross-Person corroboration pairs "
            "from ``enrichments/topic_consensus.json`` filtered to topics in the current "
            "hit page (or the top-referenced topic set when no ``kg_topic`` hits are "
            "present). Never null unless the enricher output is missing / unreadable."
        ),
    )
    categories: list[SearchCategoryModel] | None = Field(
        default=None,
        description=(
            "Populated only by the player's search in category mode (``per_category``): each "
            "category the page holds, in display order, and whether it has more."
        ),
    )


class CompareSubjectRefModel(BaseModel):
    """One picker slot on ``POST /api/search/compare`` (Search v3 §S8).

    Subjects are addressed by kind + id. ``label`` is display-only — the
    server never round-trips it into retrieval scope (kind → search filter
    mapping is: person → speaker substring, topic → topic substring,
    episode → episode_id exact, feed/show → feed substring).
    """

    kind: Literal["person", "topic", "episode", "feed", "show"] = Field(
        description=(
            "Subject class. Maps to a ``structured_corpus_search`` scope: "
            "person → speaker=, topic → topic=, episode → episode_id=, "
            "feed / show → feed=."
        ),
    )
    id: str = Field(
        min_length=1,
        description=(
            "Subject identifier. Bare id or label — the server uses it as the "
            "scope value (substring for person / topic / feed, exact for episode). "
            "For persons the client typically passes the display name (matches "
            "the current speaker= filter), for topics the ``topic:…`` id or bare "
            "label, for episodes the corpus-stable ``episode_id``."
        ),
    )
    label: str | None = Field(
        default=None,
        description="Display-only label; server echoes it back in the response pack.",
    )


class CompareBriefingPackModel(BaseModel):
    """One side of a Compare response (Search v3 §S8).

    Wraps a single ``build_briefing_pack`` call — the API used
    unchanged. ``rendered`` is the LITM-positioned text (critical /
    supporting / caveats) the caller can paste into a summary card.
    ``grounded`` is True when the pack has a top insight; the judge
    summary is muted when either side reports ``grounded=false``.
    """

    subject: CompareSubjectRefModel = Field(description="Echoed subject picker slot.")
    query: str = Field(description="Query used for this side (echo of ``request.q`` or empty).")
    query_type: str = Field(default="semantic", description="Detected query intent.")
    rendered: str = Field(default="", description="LITM-positioned briefing text.")
    token_count: int = Field(default=0, ge=0)
    max_tokens: int = Field(default=2000, ge=1)
    top_insight_id: str | None = Field(
        default=None,
        description="doc_id of the top insight (null when no insight tier hit).",
    )
    top_insight_text: str = Field(
        default="",
        description="Text of the top insight (empty when null).",
    )
    supporting_segment_ids: list[str] = Field(default_factory=list)
    supporting_segment_texts: list[str] = Field(default_factory=list)
    coverage_summary: dict[str, Any] = Field(
        default_factory=dict,
        description="``{show_ids, episode_count, date_range}`` (from build_briefing_pack).",
    )
    confidence_p50: float = Field(default=0.0)
    result_count: int = Field(
        default=0,
        ge=0,
        description="Number of hits retrieved for this subject.",
    )
    grounded: bool = Field(
        default=False,
        description="True when ``top_insight_id`` is non-null (has synthesized insight).",
    )


class SearchCompareRequest(BaseModel):
    """Request body for ``POST /api/search/compare`` (Search v3 §S8)."""

    subject_a: CompareSubjectRefModel
    subject_b: CompareSubjectRefModel
    q: str = Field(
        default="",
        description=(
            "Optional shared query. When empty the two subjects are compared "
            "on their whole-corpus presence — the underlying "
            "``structured_corpus_search`` uses the subject label as the query "
            "in that case (fallback)."
        ),
    )
    path: str | None = Field(
        default=None,
        description="Corpus output dir (contains search/). Omit to use server default.",
    )
    top_k: int = Field(default=10, ge=1, le=100)
    max_tokens: int = Field(default=2000, ge=1, le=8000)
    insight_types: list[str] | None = Field(
        default=None,
        description=(
            "Optional GIL v1.1 insight_type filter — one of "
            "``claim`` / ``recommendation`` / ``observation`` / "
            "``question`` / ``unknown``. Narrows both subjects symmetrically: "
            "only insight-tier hits whose ``metadata.insight_type`` is in the "
            "allowed set contribute to each pack's ``top_insight`` / "
            "confidence rollup. Segment-tier hits (supporting evidence) are "
            "preserved. ``None`` or an empty list is a no-op."
        ),
    )


class SearchCompareResponse(BaseModel):
    """Response for ``POST /api/search/compare`` (Search v3 §S8).

    Wraps ``build_briefing_pack`` twice — no LanceDB native combine site;
    ``make lint-search-v3`` remains green.
    """

    pack_a: CompareBriefingPackModel
    pack_b: CompareBriefingPackModel
    judge_summary: str | None = Field(
        default=None,
        description=(
            "Deterministic comparison summary (RFC-107 §S8 acceptance: hidden "
            "when either pack reports ``grounded=false``). Compares confidence "
            "p50, episode coverage, and top-insight score across the two sides. "
            "Never an LLM call — CI stays airgapped."
        ),
    )
    error: str | None = None
    detail: str | None = None


class RelatedNodeModel(BaseModel):
    """One corpus-graph node projected for a relational-query result (RFC-094 / #882)."""

    id: str
    type: str
    text: str = ""
    show_id: str = ""
    episode_id: str = ""


class RelationalListResponse(BaseModel):
    """Response for the flat relational endpoints (positions / insights-about / …)."""

    subject: str = Field(description="The queried subject id (person/entity/insight/podcast).")
    results: list[RelatedNodeModel] = Field(default_factory=list)
    truncated: bool = Field(
        default=False,
        description=(
            "Served from rows: the subject's scope held more items than the cap, and the answer "
            "is over the newest of them."
        ),
    )
    error: str | None = None


class RelationalShowSource(BaseModel):
    """A cross-show group's show: KG's source id and the show's title (GI 4.0 R3b)."""

    source_id: str | None = None
    source_title: str | None = None


class RelationalGroupedResponse(BaseModel):
    """Response for the grouped relational endpoints (who-said / cross-show).

    ``groups`` maps a grouping key (person id for who-said, podcast/show id for
    cross-show) to the related nodes in that group.
    """

    subject: str = Field(description="The queried topic id.")
    groups: dict[str, list[RelatedNodeModel]] = Field(default_factory=dict)
    sources: dict[str, RelationalShowSource] | None = Field(
        default=None,
        description=(
            "cross-show only: each group key's show, as KG's source id (``podcast:`` + the slug "
            "of the feed id, the id the Podcast node gets at GI 4.0 R3b) and its title. "
            "``source_id`` is null when no episode of the show carries a feed id."
        ),
    )
    truncated: bool = Field(
        default=False,
        description=(
            "Served from rows: the subject's scope held more items than the cap, and the answer "
            "is over the newest of them."
        ),
    )
    error: str | None = None


class InsightDetailResponse(BaseModel):
    """An insight's own content, resolved from the full corpus graph (out-of-slice).

    Lets a viewer render an insight whose node isn't in the loaded artifact — e.g.
    drilling into a corpus-wide timeline mention. ``error`` is set (results empty)
    when no corpus is configured or the id isn't an insight.
    """

    subject: str = Field(description="The queried insight id.")
    text: str = ""
    insight_type: str = ""
    grounded: bool = False
    episode_id: str = ""
    show_id: str = ""
    quotes: list[RelatedNodeModel] = Field(default_factory=list)
    topics: list[RelatedNodeModel] = Field(default_factory=list)
    entities: list[RelatedNodeModel] = Field(default_factory=list)
    truncated: bool = Field(
        default=False,
        description=(
            "Served from rows: the subject's scope held more items than the cap, and the answer "
            "is over the newest of them."
        ),
    )
    error: str | None = None


class QueryActivityBucket(BaseModel):
    """One day's search count (PRD-033 FR6.2)."""

    date: str = Field(description="UTC calendar day, YYYY-MM-DD.")
    count: int = Field(ge=0)


class QueryActivityResponse(BaseModel):
    """Response for GET /api/corpus/query-activity — daily search volume."""

    total: int = Field(default=0, ge=0)
    buckets: list[QueryActivityBucket] = Field(default_factory=list)
    error: str | None = None


class ExploreApiResponse(BaseModel):
    """Response for GET /api/explore (filters) or natural-language ``gi query`` (UC4)."""

    kind: Literal["explore", "natural_language"]
    error: str | None = None
    detail: str | None = None
    data: dict[str, Any] | None = Field(
        default=None,
        description="Explore-shaped GI JSON when ``kind`` is ``explore``.",
    )
    question: str | None = None
    answer: dict[str, Any] | None = Field(
        default=None,
        description="UC4 answer (explore-shaped or topic leaderboard).",
    )
    explanation: str | None = None


class CorpusFeedItem(BaseModel):
    """One feed row for GET /api/corpus/feeds."""

    feed_id: str = Field(description="Normalized feed id; empty string if missing in metadata.")
    audience: Optional[Literal["public", "review"]] = Field(
        default=None, description=AUDIENCE_FIELD_DESCRIPTION
    )
    source_id: str | None = Field(
        default=None,
        description=(
            "KG's id for this show: ``podcast:`` + the slug of ``feed_id`` (GI 4.0 R3b). Null when "
            "the feed id is empty."
        ),
    )
    display_title: str | None = Field(
        default=None,
        description="Feed title from metadata when present.",
    )
    title_original: str | None = Field(
        default=None,
        description=(
            "The show's name as published when ``display_title`` is its English translation "
            "(#2776); null for an English show."
        ),
    )
    episode_count: int = Field(ge=0, description="Episodes under this feed id in the catalog scan.")
    language: str | None = Field(
        default=None,
        description=(
            "Feed language as a normalized primary subtag ('en'), or null (#2176). The operator "
            "viewer's shows library consumes this row and had no language data at all before."
        ),
    )
    image_url: str | None = Field(
        default=None,
        description="Feed artwork URL from metadata when present (first non-empty seen).",
    )
    image_local_relpath: str | None = Field(
        default=None,
        description=("Corpus-relative path to downloaded feed art when file exists."),
    )
    rss_url: str | None = Field(
        default=None,
        description="RSS / feed URL from ``feed.url`` in metadata when present.",
    )
    podcast_ns: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The show's Podcasting 2.0 tags (RFC-136): ``elements`` (every ``podcast:`` element "
            "of the channel as the feed gave it) and ``fields`` (the typed values). Null when the "
            "feed has none or was not read since capture began."
        ),
    )
    podcast_ns_episode_tags: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "RFC-136: for each Podcasting 2.0 tag the show's items carry, how many of its "
            "episodes in the corpus carry it."
        ),
    )
    description: str | None = Field(
        default=None,
        description="Feed description from ``feed.description`` in metadata when present.",
    )
    description_original: str | None = Field(
        default=None,
        description=(
            "The show's description as published when ``description`` is its English translation "
            "(#2776); null for an English show."
        ),
    )


class CorpusFeedsResponse(BaseModel):
    """Response for GET /api/corpus/feeds."""

    path: str = Field(description="Resolved corpus root.")
    feeds: list[CorpusFeedItem] = Field(default_factory=list)


class FeedSignalTopic(BaseModel):
    """One aggregated topic for a show (UXS-015 / RFC-104 show landing)."""

    topic_id: str
    label: str
    episode_count: int = Field(ge=1, description="Episodes of this show that mention the topic.")
    velocity: float | None = Field(
        default=None,
        description="Corpus temporal_velocity for this topic (for bubble sizing); None if unknown.",
    )
    corpus_episode_count: int | None = Field(
        default=None,
        ge=1,
        description="Episodes in the WHOLE corpus that mention the topic; None if unknown.",
    )
    corpus_episode_total: int | None = Field(
        default=None,
        ge=1,
        description="Episodes in the whole corpus — the denominator behind `lift`.",
    )
    lift: float | None = Field(
        default=None,
        description=(
            "Distinctiveness: the topic's share of this show's episodes over its share of the "
            "corpus. 1.0 = exactly the corpus base rate (says nothing about this show in "
            "particular); >1 = the show is unusually focused on it. None when the corpus base "
            "rate is unavailable."
        ),
    )


class FeedSignalPerson(BaseModel):
    """One aggregated person for a show (diarization placeholders filtered out)."""

    person_id: str
    name: str
    episode_count: int = Field(ge=1, description="Episodes of this show that mention the person.")
    role: str | None = Field(
        default=None,
        description=(
            "Strongest speaker role across this show's episodes — host > guest > mentioned, the "
            "same precedence `aggregate_role` applies on the person card. None when no episode "
            "node carried a role, which is how older KGs degrade: the chip renders unbadged rather "
            "than claiming a 'mentioned' it cannot support."
        ),
    )


class FeedSignalStoryline(BaseModel):
    """A storyline (from the topic_theme_clusters artifact) the show's topics fall into."""

    storyline_id: str = Field(description="Graph compound id (thc:…) for graph linking.")
    label: str
    topic_count: int = Field(ge=1, description="Show topics that are members of this theme.")
    anchor_topic_id: str | None = Field(
        default=None,
        description="A member topic present in this show — the click target for a topic card.",
    )
    episode_count: int = Field(
        default=0, ge=0, description="Episodes of this show touching any of its topics."
    )
    lift: float | None = Field(
        default=None,
        description=(
            "Its share of this show's episodes over its share of the whole library's; None if "
            "unknowable. Distinctiveness, as for topics (operator 2026-10-12)."
        ),
    )


class FeedSignalTheme(BaseModel):
    """A theme (``search/topic_clusters.json``, ``tc:``) the show's topics fall into."""

    theme_id: str = Field(description="The theme's own id (tc:…); its page opens on it.")
    label: str
    topic_count: int = Field(ge=1, description="Show topics that are members of this theme.")
    episode_count: int = Field(
        default=0, ge=0, description="Episodes of this show touching any of its topics."
    )
    lift: float | None = Field(default=None, description="As for storylines and topics.")


class FeedSignalTrend(BaseModel):
    """A show topic the corpus is currently talking about (temporal_velocity).

    Ranked on ``trend_score``, NOT on ``velocity`` — see ``_trending_topics``. ``velocity`` is
    still carried because it is what the chip displays ("2.5×"), and it answers a different,
    honest question ("is this accelerating?") from the one the ordering answers ("is this being
    talked about, lately, repeatedly?").
    """

    topic_id: str
    label: str
    velocity: float = Field(description="Last-month count over the 6-month average.")
    trend_score: float = Field(
        default=0.0,
        description="Recency-decayed mention volume x week-spread (#1931). The sort key.",
    )
    episode_count: int = Field(ge=1, description="Episodes of this show that mention the topic.")


class FeedGroundingSummary(BaseModel):
    """Show-level grounding: pooled quote-backing rate across the show's EPISODES (#1927)."""

    grounded_insights: int = Field(ge=0)
    total_insights: int = Field(ge=0)
    rate: float = Field(ge=0.0, le=1.0, description="grounded_insights / total_insights.")
    episode_count: int = Field(
        ge=0,
        description=(
            "Show episodes with grounding data. Was people_count until #1927, when the metric "
            "moved off per-person because ungrounded insights have no speaker to attribute."
        ),
    )


class FeedRecurringPair(BaseModel):
    """One topic pair this show returns to across its own episodes (#1932)."""

    topic_a_id: str
    topic_b_id: str
    topic_a_label: str
    topic_b_label: str
    episode_count: int = Field(ge=2, description="Episodes of THIS show carrying both topics.")


class FeedConnectivity(BaseModel):
    """How much a show returns to the same topic combinations — OPERATOR ONLY (#1932).

    Measures the CORPUS, not the content. It reflects how a show interacts with our extraction
    over the episodes we happen to have sampled, and it moves when a feed is deepened, label
    variants are merged, or a floor is retuned. Comparable across shows only via
    ``recurring_pair_rate``; raw counts scale with ``episodes_scanned``.

    Deliberately absent from ``AppPodcastSignalsResponse``: a listener would read a low rate as a
    quality verdict, when narrative journalism scoring low is that format working as intended
    (measured: a technical interview show 1.24/episode, a narrative news show 0.014).
    """

    recurring_pairs: int = Field(ge=0, description="Topic pairs in >= 2 of this show's episodes.")
    recurring_pair_rate: float = Field(
        ge=0.0, description="recurring_pairs / episodes_scanned — the cross-show comparable."
    )
    episodes_scanned: int = Field(ge=0)
    top_recurring_pairs: list[FeedRecurringPair] = Field(
        default_factory=list, description="What this show keeps coming back to."
    )


class CorpusFeedSignalsResponse(BaseModel):
    """Response for GET /api/corpus/feed-signals — show-level aggregate signals.

    Aggregates the Topic + Person nodes across a feed's episode KGs (each per-episode
    KG carries only that episode's entities, so counting nodes = "mentions in that
    episode"), then folds in corpus-scope enrichment (themes, velocity, grounding)
    projected onto the show's entities. Cross-show overlap is a deferred follow-up.
    """

    path: str = Field(description="Resolved corpus root.")
    feed_id: str
    episode_count: int = Field(ge=0, description="Episodes scanned for this feed.")
    top_topics: list[FeedSignalTopic] = Field(default_factory=list)
    key_people: list[FeedSignalPerson] = Field(default_factory=list)
    recurring_guests: list[FeedSignalPerson] = Field(
        default_factory=list, description="People in ≥2 of this show's episodes."
    )
    dominant_storylines: list[FeedSignalStoryline] = Field(default_factory=list)
    dominant_themes: list[FeedSignalTheme] = Field(default_factory=list)
    trending_topics: list[FeedSignalTrend] = Field(default_factory=list)
    grounding: FeedGroundingSummary | None = None
    connectivity: FeedConnectivity | None = None


class AppPodcastSignalsResponse(BaseModel):
    """Consumer projection of a show's signals (GET /api/app/podcasts/{feed_id}/signals).

    A listener-shaped subset of the operator feed-signals: what the show is about
    (topics + themes), who's on it (key people + recurring guests), and what's heating
    up (trending). The operator-only grounding/QA score is intentionally omitted.
    """

    feed_id: str
    episode_count: int = Field(ge=0, description="Episodes scanned for this show.")
    top_topics: list[FeedSignalTopic] = Field(default_factory=list)
    key_people: list[FeedSignalPerson] = Field(default_factory=list)
    recurring_guests: list[FeedSignalPerson] = Field(default_factory=list)
    dominant_storylines: list[FeedSignalStoryline] = Field(default_factory=list)
    dominant_themes: list[FeedSignalTheme] = Field(default_factory=list)
    trending_topics: list[FeedSignalTrend] = Field(default_factory=list)


class CilDigestTopicPill(BaseModel):
    """One CIL topic chip for digest / library (bridge identity + optional topic cluster)."""

    topic_id: str = Field(description="Canonical ``topic:…`` id from bridge.json.")
    label: str = Field(description="Human label (bridge display_name or derived from id).")
    in_topic_cluster: bool = Field(
        default=False,
        description="True when this topic_id is a member of a multi-topic cluster artifact.",
    )
    topic_cluster_compound_id: str | None = Field(
        default=None,
        description="Viewer compound parent ``tc:…`` when ``in_topic_cluster``.",
    )


class CorpusEpisodeListItem(BaseModel):
    """Summary row for GET /api/corpus/episodes."""

    content_type: Optional[str] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The item's content type; omitted for a podcast episode.",
    )
    metadata_relative_path: str
    audience: Optional[Literal["public", "review"]] = Field(
        default=None, description=AUDIENCE_FIELD_DESCRIPTION
    )
    feed_id: str
    source_id: str | None = Field(
        default=None,
        description=(
            "KG's id for the row's show: ``podcast:`` + the slug of ``feed_id`` (GI 4.0 R3b). "
            "Focus the show node by this, not by a slug of the title."
        ),
    )
    feed_display_title: str | None = Field(
        default=None,
        description="Feed title from episode metadata when present.",
    )
    feed_rss_url: str | None = Field(
        default=None,
        description="RSS URL from ``feed.url`` (this row or any episode in the feed).",
    )
    feed_description: str | None = Field(
        default=None,
        description="From ``feed.description`` (this row or any episode in the feed).",
    )
    feed_display_title_original: str | None = Field(
        default=None,
        description="The show's source name when feed_display_title is its English (#2776). "
        "Null otherwise.",
    )
    feed_description_original: str | None = Field(
        default=None,
        description="The show's source description when feed_description is its English "
        "(#2776). Null otherwise.",
    )
    topics: list[str] = Field(
        default_factory=list,
        description="Summary-derived strings (capped); not used as list-row chips in the viewer.",
    )
    summary_title: str | None = Field(
        default=None,
        description="Summary headline from metadata (same shape as digest rows for list UI).",
    )
    summary_bullets_preview: list[str] = Field(
        default_factory=list,
        description="Up to four summary bullets (same cap as digest rows).",
    )
    summary_preview: str | None = Field(
        default=None,
        description="Compact recap for list rows (summary title, bullets, or truncated prose).",
    )
    episode_id: str | None = None
    episode_title: str
    episode_title_original: str | None = Field(
        default=None,
        description="A translated episode's source title; episode_title is its English (#2776). "
        "Null for an episode in English.",
    )
    publish_date: str | None = Field(
        default=None,
        description="YYYY-MM-DD when parseable from metadata.",
    )
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    feed_image_url: str | None = Field(
        default=None,
        description="From ``feed.image_url`` in metadata when present.",
    )
    episode_image_url: str | None = Field(
        default=None,
        description="From ``episode.image_url`` in metadata when present.",
    )
    duration_seconds: int | None = Field(
        default=None,
        ge=0,
        description="From ``episode.duration_seconds`` when present.",
    )
    episode_number: int | None = Field(
        default=None,
        ge=0,
        description="From ``episode.episode_number`` when present.",
    )
    feed_image_local_relpath: str | None = Field(
        default=None,
        description="Verified path under ``.podcast_scraper/corpus-art/`` when present.",
    )
    episode_image_local_relpath: str | None = Field(
        default=None,
        description="Verified path under ``.podcast_scraper/corpus-art/`` when present.",
    )
    cil_digest_topics: list[CilDigestTopicPill] = Field(
        default_factory=list,
        description=(
            "Reserved on list responses (always empty); "
            "CIL pills are on digest rows and episode detail."
        ),
    )
    gi_relative_path: str = Field(
        default="",
        description="Corpus-relative GI artifact path (for graph loads from list rows).",
    )
    kg_relative_path: str = Field(
        default="",
        description="Corpus-relative KG artifact path (for graph loads from list rows).",
    )
    has_gi: bool = Field(default=False, description="True when GI artifact exists on disk.")
    has_kg: bool = Field(default=False, description="True when KG artifact exists on disk.")
    has_video: bool = Field(
        default=False,
        description="True when the episode has a video enclosure or alternate (plan row 26).",
    )
    # RFC-088 chunk-8 follow-up: per-episode enrichment availability flags.
    # Populated from `metadata/enrichments/{stem}.{id}.json` presence for
    # each episode-scope enricher (currently insight_density). Cheap probe —
    # caller knows whether a drill-down to
    # `/api/corpus/episode/enrichments/{id}` will return a 200 or 404.
    enrichments_available: dict[str, bool] = Field(
        default_factory=dict,
        description=(
            "Per-enricher availability flags for episode-scope enrichers " "(e.g. insight_density)."
        ),
    )


class CorpusEpisodesResponse(BaseModel):
    """Response for GET /api/corpus/episodes."""

    path: str
    feed_id: str | None = Field(
        default=None,
        description="Echo of filter when set; null when listing all feeds.",
    )
    items: list[CorpusEpisodeListItem] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = Field(
        default=0,
        ge=0,
        description=(
            "Total cumulative-unique episode count across all runs that match the "
            "request's filters (feed_id, q, topic_q, since, until, has_gi, has_kg, "
            "topic_cluster_only). Independent of pagination ``limit``/``cursor`` — "
            "callers can render 'X of Y' counts (v2.6.1 #818/#819)."
        ),
    )


class CorpusEpisodeDetailResponse(BaseModel):
    """Response for GET /api/corpus/episodes/detail."""

    path: str
    feed_display_title: Optional[str] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The source's title, for an item that is not a podcast episode (a podcast's "
        "is in GET /api/corpus/feeds).",
    )
    content_type: Optional[str] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The item's content type; omitted for a podcast episode.",
    )
    metadata_relative_path: str
    feed_id: str
    feed_rss_url: str | None = Field(
        default=None,
        description="RSS URL from ``feed.url`` (this row or any episode in the feed).",
    )
    feed_description: str | None = Field(
        default=None,
        description="From ``feed.description`` (this row or any episode in the feed).",
    )
    episode_id: str | None = None
    episode_title: str
    episode_title_original: str | None = Field(
        default=None,
        description="A translated episode's source title; episode_title is its English (#2776). "
        "Null for an episode in English.",
    )
    episode_description: str | None = Field(
        default=None,
        description="The episode's description as served: its English when the translation kept "
        "one (episode_description_original is then the source's), else the feed's text.",
    )
    episode_description_original: str | None = Field(
        default=None,
        description="A translated episode's source description, when its English was kept "
        "(#2776). Null otherwise.",
    )
    podcast_title_original: str | None = Field(
        default=None,
        description="The show's source name when its feed's show.translation.json gave its "
        "English (#2776). Null otherwise.",
    )
    podcast_description_original: str | None = Field(
        default=None,
        description="The show's source description when feed_description is its English "
        "(#2776). Null otherwise.",
    )
    publish_date: str | None = None
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    summary_title: str | None = None
    summary_bullets: list[str] = Field(default_factory=list)
    summary_text: str | None = Field(
        default=None,
        description="The prose summary; without prose, raw_text or short_summary as before.",
    )
    gi_relative_path: str
    kg_relative_path: str
    bridge_relative_path: str = Field(
        description="Sibling ``.bridge.json`` path from metadata stem.",
    )
    has_gi: bool = False
    has_kg: bool = False
    has_bridge: bool = Field(
        description="True when ``bridge_relative_path`` exists on disk.",
    )
    feed_image_url: str | None = Field(
        default=None,
        description="From ``feed.image_url`` in metadata when present.",
    )
    episode_image_url: str | None = Field(
        default=None,
        description="From ``episode.image_url`` in metadata when present.",
    )
    duration_seconds: int | None = Field(
        default=None,
        ge=0,
        description="From ``episode.duration_seconds`` when present.",
    )
    episode_number: int | None = Field(
        default=None,
        ge=0,
        description="From ``episode.episode_number`` when present.",
    )
    feed_image_local_relpath: str | None = Field(
        default=None,
        description="Verified local artwork path when file exists on disk.",
    )
    episode_image_local_relpath: str | None = Field(
        default=None,
        description="Verified local artwork path when file exists on disk.",
    )
    cil_digest_topics: list[CilDigestTopicPill] = Field(
        default_factory=list,
        description="CIL topic pills from bridge (cluster-first order).",
    )
    transcript_relative_path: str | None = Field(
        default=None,
        description=(
            "Corpus-root-relative path to the raw transcript text file, when "
            "the episode's metadata JSON carries ``content.transcript_file_path`` "
            "(or the legacy ``content.transcript_file`` field). ``None`` when "
            "the metadata omits the reference — for example on episodes that "
            "were ingested by a summary-only path. Consumers open the transcript "
            "via ``GET /api/corpus/text-file?path=<root>&relpath=<transcript>``."
        ),
    )
    transcript_original_relative_path: str | None = Field(
        default=None,
        description=(
            "A translated episode's transcript in its own language (``<stem>.<lang>.txt`` beside "
            "``transcript_relative_path``, which is the English), opened the same way. ``None`` "
            "for an episode served in one language (Studio walk S2)."
        ),
    )
    audio_url: str | None = Field(
        default=None,
        description=(
            "The episode's enclosure as the feed gives it (``content.media_url``; served from rows "
            "the item's ``type_attrs.media_url``), unchanged: a client plays it directly. ``None`` "
            "when the feed gives none."
        ),
    )
    audio_relative_path: str | None = Field(
        default=None,
        description=(
            "Corpus-root-relative path of the run's persisted audio file "
            "(``content.audio_relpath`` under its run), only while that file exists: an offloaded "
            "episode's local copy is evicted. Played through ``GET /api/corpus/media``. ``None`` "
            "served from rows, which keep no media path."
        ),
    )
    bridge_partition: "BridgePartitionSummary | None" = Field(
        default=None,
        description=(
            "Per-episode ``{gi_only, kg_only, both}`` identity partition counts "
            "derived from ``bridge.json::identities``. ``None`` when the bridge "
            "file is missing or unreadable. Meaningful for the first time "
            "post-#654 (previous threshold produced a mechanical ``both = 10 × "
            "episode_count`` distribution)."
        ),
    )


class BridgePartitionSummary(BaseModel):
    """Counts of identity membership across GI / KG layers in bridge.json.

    #656 Stage B: drives the per-episode bridge indicator on
    ``EpisodeDetailPanel``. Each identity (topic / person / org) is
    classified from its ``sources: {gi, kg}`` flags:

      * ``gi_only`` — ``gi=True``, ``kg=False``.
      * ``kg_only`` — ``gi=False``, ``kg=True``.
      * ``both``    — both flags ``True``.
      * ``total``   — sum of the three above (identities present in
        neither layer are never emitted by the builder, so this also
        equals ``len(identities)``).

    Per-type splits (topic / person / org) are reserved for a follow-up
    surface (hover detail) — intentionally omitted here.
    """

    gi_only: int = Field(ge=0)
    kg_only: int = Field(ge=0)
    both: int = Field(ge=0)
    total: int = Field(ge=0)


class CorpusSimilarEpisodeItem(BaseModel):
    """One deduped peer episode from GET /api/corpus/episodes/similar."""

    score: float
    feed_id: str = Field(description="Normalized feed id (empty when unknown).")
    episode_id: str | None = None
    episode_title: str = Field(
        default="",
        description="From catalog when the episode is listed; otherwise empty.",
    )
    metadata_relative_path: str | None = Field(
        default=None,
        description="Catalog metadata path when known; use with episodes/detail.",
    )
    publish_date: str | None = None
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    doc_type: str | None = Field(
        default=None,
        description="Vector doc_type of the highest-scoring chunk for this episode.",
    )
    snippet: str = Field(default="", description="Chunk text from the index hit.")
    feed_image_url: str | None = Field(
        default=None,
        description="From catalog when the peer episode is listed.",
    )
    episode_image_url: str | None = Field(
        default=None,
        description="From catalog when the peer episode is listed.",
    )
    duration_seconds: int | None = Field(default=None, ge=0)
    episode_number: int | None = Field(default=None, ge=0)
    feed_image_local_relpath: str | None = None
    episode_image_local_relpath: str | None = None


class CorpusSimilarEpisodesResponse(BaseModel):
    """Response for GET /api/corpus/episodes/similar."""

    path: str
    source_metadata_relative_path: str
    query_used: str = ""
    items: list[CorpusSimilarEpisodeItem] = Field(default_factory=list)
    error: str | None = Field(
        default=None,
        description="Machine-readable: insufficient_text, no_index, embed_failed, …",
    )
    detail: str | None = None


class CorpusDigestRow(BaseModel):
    """One ranked digest row."""

    content_type: Optional[str] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The item's content type; omitted for a podcast episode.",
    )
    metadata_relative_path: str
    feed_id: str
    feed_display_title: str | None = Field(
        default=None,
        description="Feed title from episode metadata when present.",
    )
    feed_rss_url: str | None = Field(
        default=None,
        description="RSS URL from ``feed.url`` (this row or any episode in the feed).",
    )
    feed_description: str | None = Field(
        default=None,
        description="From ``feed.description`` (this row or any episode in the feed).",
    )
    feed_display_title_original: str | None = Field(
        default=None,
        description="The show's source name when feed_display_title is its English (#2776). "
        "Null otherwise.",
    )
    feed_description_original: str | None = Field(
        default=None,
        description="The show's source description when feed_description is its English "
        "(#2776). Null otherwise.",
    )
    episode_id: str | None = None
    episode_title: str
    episode_title_original: str | None = Field(
        default=None,
        description="A translated episode's source title; episode_title is its English (#2776). "
        "Null for an episode in English.",
    )
    publish_date: str | None = None
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    summary_title: str | None = None
    summary_bullets_preview: list[str] = Field(default_factory=list)
    summary_bullet_graph_topic_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Parallel to summary_bullets_preview: topic:{slug} hints from each bullet text "
            "(graph_id_utils.slugify_label), for Digest → Graph topic focus."
        ),
    )
    summary_preview: str | None = Field(
        default=None,
        description="Compact recap for list cards (aligned with Library episode list).",
    )
    gi_relative_path: str
    kg_relative_path: str
    has_gi: bool = False
    has_kg: bool = False
    feed_image_url: str | None = Field(default=None, description="From metadata when present.")
    episode_image_url: str | None = Field(default=None, description="From metadata when present.")
    duration_seconds: int | None = Field(default=None, ge=0)
    episode_number: int | None = Field(default=None, ge=0)
    feed_image_local_relpath: str | None = Field(default=None, description="Verified local path.")
    episode_image_local_relpath: str | None = Field(
        default=None, description="Verified local path."
    )
    cil_digest_topics: list[CilDigestTopicPill] = Field(
        default_factory=list,
        description="CIL topic pills from bridge (cluster-first order); empty when no bridge.",
    )


class CorpusDigestTopicHit(BaseModel):
    """Semantic topic hit scoped to digest window."""

    metadata_relative_path: str | None = None
    episode_title: str = ""
    feed_id: str = ""
    feed_display_title: str | None = Field(
        default=None,
        description="Feed title from catalog when present.",
    )
    feed_rss_url: str | None = Field(
        default=None,
        description="RSS URL from catalog row or sibling episode in the feed.",
    )
    feed_description: str | None = Field(
        default=None,
        description="Feed description from catalog row or sibling episode in the feed.",
    )
    score: float | None = None
    summary_preview: str | None = Field(
        default=None,
        description="Compact recap from catalog row when joined.",
    )
    episode_id: str | None = None
    publish_date: str | None = Field(
        default=None,
        description="Episode publish day from catalog (YYYY-MM-DD) when joined.",
    )
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    gi_relative_path: str = ""
    kg_relative_path: str = ""
    has_gi: bool = False
    has_kg: bool = False
    feed_image_url: str | None = Field(default=None, description="From catalog row when joined.")
    episode_image_url: str | None = Field(default=None, description="From catalog row when joined.")
    duration_seconds: int | None = Field(default=None, ge=0)
    episode_number: int | None = Field(default=None, ge=0)
    feed_image_local_relpath: str | None = Field(default=None, description="Verified local path.")
    episode_image_local_relpath: str | None = Field(
        default=None, description="Verified local path."
    )


class CorpusDigestTopicBand(BaseModel):
    """Topic heading + hits for Digest tab."""

    topic_id: str
    label: str
    query: str
    graph_topic_id: str = Field(
        description=(
            "GI/KG topic node id (topic:{slug}) from the band label, or empty when no episode "
            "names that topic (node-episodes has none), so the band does not link an empty rail."
        ),
    )
    hits: list[CorpusDigestTopicHit] = Field(default_factory=list)


class CorpusDigestResponse(BaseModel):
    """Response for GET /api/corpus/digest."""

    path: str
    window: Literal["all", "24h", "7d", "1mo", "since"]
    window_start_utc: str
    window_end_utc: str
    compact: bool
    rows: list[CorpusDigestRow] = Field(default_factory=list)
    rows_in_window: int = Field(
        default=0,
        description="Episodes in the window; ``rows`` is a per-show sample of them, capped.",
    )
    topics: list[CorpusDigestTopicBand] = Field(default_factory=list)
    topics_unavailable_reason: str | None = None


class CorpusStatsResponse(BaseModel):
    """Response for GET /api/corpus/stats (dashboard histograms)."""

    path: str
    publish_month_histogram: dict[str, int] = Field(
        default_factory=dict,
        description="YYYY-MM keys → episode count from catalog publish_date.",
    )
    catalog_episode_count: int = Field(
        0,
        description="Total catalog rows (metadata files); may exceed histogram sum.",
    )
    catalog_feed_count: int = Field(
        0,
        description="Distinct non-empty feed_id values in the catalog (normalized).",
    )
    digest_topics_configured: int = Field(
        0,
        description="Digest topic bands from server config.",
    )


class CoverageByMonthItem(BaseModel):
    """One publish-month bucket for GI/KG coverage (dashboard)."""

    month: str = Field(description="YYYY-MM from episode publish_date.")
    total: int = Field(ge=0)
    with_gi: int = Field(ge=0)
    with_kg: int = Field(ge=0)
    with_both: int = Field(ge=0)


class CoverageFeedItem(BaseModel):
    """Per-feed GI/KG coverage counts (dashboard)."""

    feed_id: str
    display_title: str
    total: int = Field(ge=0)
    with_gi: int = Field(ge=0)
    with_kg: int = Field(ge=0)


class CoverageTypeItem(BaseModel):
    """One content type the corpus holds, with what coverage counted of it."""

    content_type: str
    label: str
    registered: bool = Field(description="False: no installed code registers the type.")
    counted: bool = Field(description="False: its stages are unknown, so no gap is claimed.")
    total: int = Field(ge=0, description="Served items.")
    expects_kg: bool = False
    expects_gi: bool = False
    with_kg: int = Field(default=0, ge=0)
    with_gi: int = Field(default=0, ge=0)
    missing_kg: int = Field(default=0, ge=0, description="0 when the type expects no KG.")
    missing_gi: int = Field(default=0, ge=0, description="0 when the type expects no GI.")
    unlisted: int = Field(
        default=0,
        ge=0,
        description="Items Studio lists nowhere: their type is not catalogued, or they have no "
        "metadata path.",
    )


class CorpusCoverageResponse(BaseModel):
    """Response for GET /api/corpus/coverage."""

    path: str
    total_episodes: int = Field(ge=0)
    with_gi: int = Field(ge=0)
    with_kg: int = Field(ge=0)
    with_both: int = Field(ge=0)
    with_neither: int = Field(ge=0)
    by_month: list[CoverageByMonthItem] = Field(default_factory=list)
    by_feed: list[CoverageFeedItem] = Field(default_factory=list)
    by_type: Optional[list[CoverageTypeItem]] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Every type the corpus holds; omitted when it holds only podcasts and news. "
        "The figures above count podcast episodes alone.",
    )


class TopPersonItem(BaseModel):
    """One row for GET /api/corpus/persons/top."""

    person_id: str = Field(description='Canonical id, e.g. "person:slug".')
    display_name: str
    episode_count: int = Field(ge=0)
    insight_count: int = Field(ge=0)
    top_topics: list[str] = Field(
        default_factory=list,
        description="Up to three canonical topic ids (ABOUT targets of grounded insights).",
    )


class CorpusTopPersonsResponse(BaseModel):
    """Response for GET /api/corpus/persons/top."""

    path: str
    persons: list[TopPersonItem] = Field(default_factory=list)
    total_persons: int = Field(
        ge=0,
        description="Distinct Person node ids seen across GI artifacts.",
    )


class CorpusRunSummaryItem(BaseModel):
    """Compact row parsed from a ``run.json`` under the corpus tree."""

    relative_path: str
    run_id: str = ""
    created_at: str | None = None
    run_duration_seconds: float | None = None
    episodes_scraped_total: int | None = None
    errors_total: int | None = None
    gi_artifacts_generated: int | None = None
    kg_artifacts_generated: int | None = None
    time_scraping_seconds: float | None = None
    time_parsing_seconds: float | None = None
    time_normalizing_seconds: float | None = None
    time_io_and_waiting_seconds: float | None = None
    episode_outcomes: dict[str, int] = Field(
        default_factory=dict,
        description="Counts for ok / failed / skipped from ``metrics.episode_statuses``.",
    )
    # #656 Stage B: surface the #652 Part B post-extraction filter counters so
    # the dashboard can render a "Pipeline cleanup" summary per run. Each
    # counter is a total across the run; ``None`` means the field was absent
    # (legacy run or metrics.json schema mismatch).
    ads_filtered_count: int | None = None
    dialogue_insights_dropped_count: int | None = None
    topics_normalized_count: int | None = None
    entity_kinds_repaired_count: int | None = None
    # #656 Stage D: pre-extraction ad-region excision counters (#663). Each
    # is a run total; ``None`` on runs predating the counters.
    ad_chars_excised_preroll: int | None = None
    ad_chars_excised_postroll: int | None = None
    ad_episodes_with_excision_count: int | None = None
    # #1269 / UXS-006 §6.5: stable feed directory name inferred from the
    # ``feeds/<stable_feed_dir>/run_*/run.json`` layout. Each run.json is
    # scoped to a single (feed, timestamp) — the dashboard's Feed history
    # grid aggregates the flat response client-side by ``feed_id``. ``None``
    # for legacy layouts that did not nest runs under ``feeds/``.
    feed_id: str | None = None


class CorpusRunsSummaryResponse(BaseModel):
    """Response for GET /api/corpus/runs/summary."""

    path: str
    runs: list[CorpusRunSummaryItem] = Field(default_factory=list)


class CorpusResolveEpisodesRequest(BaseModel):
    """Body for POST /api/corpus/resolve-episode-artifacts."""

    episode_ids: list[str] = Field(
        min_length=1,
        description="Logical episode ids from metadata (same as catalog episode_id).",
    )
    path: str | None = Field(
        default=None,
        description="Corpus root. Omit when server default output_dir is set.",
    )


class CorpusResolvedEpisodeArtifact(BaseModel):
    """Resolved GI/KG/bridge relative paths for one episode."""

    episode_id: str
    publish_date: str | None = None
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    gi_relative_path: str | None = None
    kg_relative_path: str | None = None
    bridge_relative_path: str | None = None


class CorpusResolveEpisodesResponse(BaseModel):
    """Response for POST /api/corpus/resolve-episode-artifacts."""

    path: str
    resolved: list[CorpusResolvedEpisodeArtifact] = Field(default_factory=list)
    missing_episode_ids: list[str] = Field(default_factory=list)


class CorpusNodeEpisodesRequest(BaseModel):
    """Body for POST /api/corpus/node-episodes (cross-episode graph expand)."""

    node_id: str = Field(min_length=1, description="Viewer or canonical CIL node id.")
    path: str | None = Field(
        default=None,
        description="Corpus root. Omit when server default output_dir is set.",
    )
    max_episodes: int | None = Field(
        default=None,
        ge=1,
        description="Optional cap after stable sort by gi_relative_path; omit for all matches.",
    )
    content_types: list[str] | None = Field(
        default=None,
        description=(
            "Content types to list (RFC-134 §10): ``podcast_episode`` (the default, in "
            "``episodes``) and ``news_article`` (in ``news_items``: the news items whose KG names "
            "the node). Without it the answer is exactly the podcast one."
        ),
    )


class CorpusNodeEpisodeItem(BaseModel):
    """One episode whose bridge references the requested CIL id."""

    gi_relative_path: str | None = Field(
        description="Null when the corpus is served from rows: there is no file."
    )
    kg_relative_path: str | None = Field(
        description="Null when the corpus is served from rows: there is no file."
    )
    bridge_relative_path: str | None = Field(
        description="Null when the corpus is served from rows: there is no file."
    )
    episode_id: str | None = None
    content_type: Optional[str] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The item's content type; omitted for a podcast episode.",
    )
    # From the catalog row, so a rail lists the episode without reading its files.
    episode_title: str | None = None
    feed_id: str | None = None
    feed_title: str | None = None
    publish_date: str | None = None
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    metadata_relative_path: str | None = None


class CorpusNodeEpisodesResponse(BaseModel):
    """Response for POST /api/corpus/node-episodes."""

    path: str
    node_id: str
    episodes: list[CorpusNodeEpisodeItem] = Field(default_factory=list)
    news_items: list["NewsItem"] = Field(
        default_factory=list,
        description="News items whose KG names the node, newest first, when news_article is asked.",
    )
    truncated: bool = False
    total_matched: int | None = Field(
        default=None,
        description="Pre-cap match count when truncated is True; otherwise None.",
    )


# --- Cross-layer CIL queries (GitHub #527) ---


class CilArcEpisodeBlock(BaseModel):
    """One episode slice in a position arc or topic timeline."""

    episode_id: str
    publish_date: str | None = None
    published_at: str | None = Field(
        default=None,
        description="The full publish instant, ISO 8601 UTC with Z; publish_date is its UTC "
        "day. Null when the metadata stores no time of day. Show it in the viewer's local "
        "time.",
    )
    episode_title: str | None = None
    feed_title: str | None = None
    episode_number: int | None = None
    episode_image_url: str | None = None
    episode_image_local_relpath: str | None = None
    feed_image_url: str | None = None
    feed_image_local_relpath: str | None = None
    summary_title: str | None = None
    summary_text: str | None = None
    insights: list[dict[str, Any]] = Field(default_factory=list)


class CilPositionArcResponse(BaseModel):
    """Response for GET /api/persons/{person_id}/positions."""

    path: str
    person_id: str
    topic_id: str
    episodes: list[CilArcEpisodeBlock] = Field(default_factory=list)


class CilPersonProfileInsightRow(BaseModel):
    """One insight row inside ``CilPersonProfileResponse.topics``."""

    episode_id: str
    insight: dict[str, Any]
    insight_type: str
    position_hint: float | None = None


class CilPersonProfileQuoteRow(BaseModel):
    """Quote evidence row for a person profile."""

    episode_id: str
    quote: dict[str, Any]


class CilPersonProfileResponse(BaseModel):
    """Response for GET /api/persons/{person_id}/brief."""

    path: str
    person_id: str
    topics: dict[str, list[CilPersonProfileInsightRow]] = Field(default_factory=dict)
    quotes: list[CilPersonProfileQuoteRow] = Field(default_factory=list)


class CilTopicTimelineResponse(BaseModel):
    """Response for GET /api/topics/{topic_id}/timeline."""

    path: str
    topic_id: str
    episodes: list[CilArcEpisodeBlock] = Field(default_factory=list)


class CilTopicConversationArcWeek(BaseModel):
    """One ISO-week bucket of a topic's conversation: volume + sentiment mix."""

    week: str  # ISO year-week, e.g. "2026-W12"
    volume: int = Field(ge=0)
    negative: int = Field(ge=0)
    neutral: int = Field(ge=0)
    positive: int = Field(ge=0)
    avg_compound: float  # mean VADER compound over the week's insights, in [-1, 1]


class CilTopicConversationArcResponse(BaseModel):
    """Response for GET /api/cil/topics/{topic_id}/conversation-arc.

    The aggregate-first overview for a topic's conversation over time — weekly volume × sentiment,
    so the UI shows the *shape* of a big topic (like "AI", 1000s of insights) not a flat list. Drill
    into any week via the existing /timeline endpoint (its insights now carry ``sentiment``).
    """

    path: str
    topic_id: str
    weeks: list[CilTopicConversationArcWeek] = Field(default_factory=list)


class CilTopicPerspectiveLeader(BaseModel):
    """A multi-perspective topic for the dashboard (#1146)."""

    topic_id: str
    topic_label: str
    speaker_count: int = Field(ge=0)
    insight_count: int = Field(ge=0)


class CilTopicPerspectiveLeadersResponse(BaseModel):
    """Response for GET /api/topics/perspective-leaders (#1146)."""

    path: str
    topics: list[CilTopicPerspectiveLeader] = Field(default_factory=list)


class CilTopicPerspective(BaseModel):
    """One speaker's take on a topic — their grounded insights (operator CIL view; #1146)."""

    person_id: str
    person_name: str
    insight_count: int = Field(ge=0)
    episode_count: int = Field(ge=0)
    insights: list[dict[str, Any]] = Field(default_factory=list)  # raw GI Insight nodes


class CilTopicPerspectivesResponse(BaseModel):
    """Response for GET /api/topics/{topic_id}/perspectives (#1146): one page of the speakers."""

    path: str
    topic_id: str
    #: Every speaker, of which ``perspectives`` is one page.
    perspective_count: int | None = Field(default=None, ge=0)
    perspectives: list[CilTopicPerspective] = Field(default_factory=list)


class CilTopicTimelineMergeRequest(BaseModel):
    """Body for POST /api/topics/timeline — merged topic timeline (cluster scope)."""

    topic_ids: list[str] = Field(
        min_length=1,
        description="Topic ids (e.g. topic:…); same normalization as GET single-topic timeline.",
    )
    path: str | None = Field(
        default=None,
        description="Corpus root. Omit when server default output_dir is set.",
    )
    insight_types: str | None = Field(
        default=None,
        description="Comma-separated insight_type filter; omit for all; ``all`` or ``*`` for all.",
    )


class CilTopicTimelineMergedResponse(BaseModel):
    """Response for POST /api/topics/timeline."""

    path: str
    topic_ids: list[str]
    episodes: list[CilArcEpisodeBlock] = Field(default_factory=list)


class CilIdListResponse(BaseModel):
    """Response for GET /api/persons/{id}/topics and GET /api/topics/{id}/persons."""

    path: str
    anchor_id: str
    ids: list[str] = Field(default_factory=list)


class NewsPublisher(BaseModel):
    """A news item's publisher as the registry names it (ADR-180 rule 6)."""

    id: str
    name: str
    domain: str = ""
    icon_url: Optional[str] = Field(
        default=None,
        description=(
            "The organisation's hosted logo route when its logo is registered (corpus.assets), "
            "served from rows only; null otherwise, and the client shows no icon."
        ),
    )


class NewsVia(BaseModel):
    """The aggregator a news item came via: the publisher of its source (batch 3 item 6)."""

    id: str
    name: str


class NewsItem(BaseModel):
    """A news item as a surface shows it (news-item-1.0.md; RFC-134 §10). Metadata only: no field
    carries the article body (ADR-179). ``summary`` is set only when ``serveable`` is ``summary``;
    an item whose ``serveable`` is ``none`` is never returned."""

    content_type: Literal["news_article"] = "news_article"
    item_id: str
    title: str
    url: Optional[str] = None
    source_id: Optional[str] = None
    publisher: Optional[NewsPublisher] = None
    via: Optional[NewsVia] = Field(
        default=None,
        description=(
            "The aggregator the item came via (batch 3 item 6): its source's publisher, when that "
            "publisher did not write the article. A card reads '<publisher> · via <via.name>', or "
            "'<site> · via <via.name>' when publisher is the aggregator itself (an unregistered "
            "site). Null for a site's own feed."
        ),
    )
    site: Optional[str] = Field(
        default=None,
        description=(
            "The article URL's host without www.: the origin to show when publisher is null "
            "(a link to a site the publisher registry does not hold)."
        ),
    )
    published_at: Optional[str] = None
    language: Optional[str] = None
    byline: List[str] = Field(default_factory=list)
    editorial_type: Optional[Literal["reporting", "opinion", "analysis", "paid"]] = None
    paywalled: Optional[bool] = None
    text_status: Optional[str] = None
    node_role: Optional[str] = Field(
        default=None,
        description=(
            "Only in a node's list (node-episodes): the node's role in this item, 'author' when "
            "the node is a person who wrote it (UXS-019's 'By' marker); else null."
        ),
    )
    roundup: bool = Field(
        default=False,
        description=(
            "True when the item is a roundup: a newsletter issue covering several stories (its "
            "source's roundup_title_pattern matched its title at ingest)."
        ),
    )
    serveable: Literal["metadata", "summary"]
    summary: Optional[str] = None
    metadata_relative_path: str = ""


class WrittenAttribution(BaseModel):
    """The entity a written item's text is attributed to (an author, issuer or publisher), from
    its type's ``attribution`` hook (#2830), as its canonical entity."""

    entity_id: str
    label: str
    type: str


class DocumentSegment(BaseModel):
    """One segment of a document: a written text's paragraph, or a timed text's segment."""

    seq: int
    text: str
    start_ms: Optional[int] = None
    speaker: Optional[str] = None


class DocumentQuote(BaseModel):
    """A quote and where it is: from ``start_offset`` in segment ``start_seq`` to
    ``end_offset`` (exclusive) in ``end_seq``, in characters."""

    text: str
    start_seq: int
    start_offset: int
    end_seq: int
    end_offset: int
    speaker: Optional[str] = None
    section: Optional[str] = None
    page: Optional[int] = None
    in_text: bool = Field(description="False: its range is in another document than the shown.")


class DocumentInsight(BaseModel):
    """One shown insight of the item with its quotes."""

    id: str
    text: str
    insight_type: str
    quotes: list[DocumentQuote] = Field(default_factory=list)


class DocumentEntity(BaseModel):
    """One entity the item names."""

    id: str
    type: str
    label: str


class DocumentSourceTerms(BaseModel):
    """What an item's source says of the use of its items (``content_types.SourceTerms``)."""

    name: str
    licence: str
    url: Optional[str] = None


class DocumentCatalogueThing(BaseModel):
    """A dataset's thing for the same item, with that dataset's licence and credit line."""

    id: str
    label: str
    dataset: str
    licence: Optional[str] = None
    licence_url: Optional[str] = None
    credit: Optional[str] = None


class ItemDocumentResponse(BaseModel):
    """Response for GET /api/corpus/items/document."""

    path: str
    metadata_relative_path: str
    item_id: str
    content_type: str
    title: str
    publish_date: Optional[str] = None
    link: Optional[str] = Field(default=None, description="Where the item was published.")
    text_shown: bool = Field(description="False: the text is not shown (``text_reason``).")
    text_reason: Optional[Literal["type_does_not_show_text", "no_document"]] = None
    source_terms: Optional[DocumentSourceTerms] = Field(
        default=None, description="What the item's source says of its use, when its type knows."
    )
    catalogued_as: Optional[DocumentCatalogueThing] = Field(
        default=None, description="The thing a shown dataset states for this same item."
    )
    kind: Optional[str] = Field(default=None, description="The document kind of ``segments``.")
    kinds: list[str] = Field(default_factory=list, description="The kinds the item holds.")
    total_segments: int = 0
    offset: int = 0
    segments: list[DocumentSegment] = Field(default_factory=list)
    target_seq: Optional[int] = Field(default=None, description="The segment ``passage`` names.")
    insights: list[DocumentInsight] = Field(default_factory=list)
    entities: list[DocumentEntity] = Field(default_factory=list)


class WrittenItem(BaseModel):
    """An item of a registered written type as a search hit shows it (#2835 WP6c). Metadata only:
    no field carries its documents' text (ADR-179)."""

    metadata_relative_path: Optional[str] = Field(
        default=None,
        description="Set when Studio lists the type: what opens the item.",
    )
    passage: Optional[str] = Field(
        default=None,
        description="The best-matching paragraph, ``<document kind>.p<n>``; no text of it.",
    )
    content_type: str
    item_id: str
    title: str
    source_id: Optional[str] = None
    published_at: Optional[str] = None
    language: Optional[str] = None
    attributed_to: Optional[WrittenAttribution] = Field(
        default=None,
        description=(
            "Who the item's text is attributed to, by its type's attribution hook; null when the "
            "type has none, it names nobody, or the entity's label is not shown to the viewer."
        ),
    )


class NewsItemsResponse(BaseModel):
    """Response for GET /api/corpus/news/items."""

    path: str
    items: List[NewsItem] = Field(default_factory=list)
    total: int = 0


class NewsSummaryResponse(BaseModel):
    """Response for GET /api/corpus/news/summary: counts over every shown news item."""

    path: str
    items: int = 0
    publishers: int = 0
    teasers: int = 0
    paywalled: int = 0
    via: int = Field(
        default=0,
        description=(
            "Shown items that came via an aggregator (their via is set). Each is also counted "
            "under its publisher, so this is a separate line, not part of the publisher total."
        ),
    )


class NewsPublisherCount(NewsPublisher):
    """A publisher with the shown items it publishes (the Library's News, Publishers view)."""

    items: int = 0
    latest_published_at: Optional[str] = None


class NewsViaCount(NewsVia):
    """An aggregator with the shown items it surfaced, whatever their publisher."""

    items: int = 0


class NewsPublishersResponse(BaseModel):
    """Response for GET /api/corpus/news/publishers: every publisher a shown item names, most items
    first; ``unattributed`` counts the shown items that name none; ``via`` lists the aggregators
    with the items each surfaced (those items are also counted under their publishers)."""

    path: str
    publishers: List[NewsPublisherCount] = Field(default_factory=list)
    unattributed: int = 0
    via: List[NewsViaCount] = Field(default_factory=list)


class NewsKgNode(BaseModel):
    """A topic, person, organisation or object the item's KG names; ``role`` is ``author`` for a
    byline person."""

    id: str
    type: str
    label: str
    role: Optional[str] = None


class NewsItemDetailResponse(BaseModel):
    """Response for GET /api/corpus/news/item: the item, its KG file and the nodes it names."""

    path: str
    item: NewsItem
    kg_relative_path: Optional[str] = None
    kg_nodes: List[NewsKgNode] = Field(default_factory=list)


class AppClusterCardWithNews(AppClusterCard):
    """A theme or storyline card with its news articles (asked for with ``news=1``; the news
    release's piece F). Without the ask, the card is :class:`AppClusterCard`, which still counts
    the articles in ``counts`` (RFC-139 §6: the setting hides them, the card says how many)."""

    articles: list[NewsItem] = Field(
        default_factory=list,
        description=(
            "The news items of every member topic (members' news_item_ids), de-duplicated, newest "
            "first; never a serveable-none item and never body text."
        ),
    )
    article_count: int = Field(default=0, description="len(articles); episode_count is unchanged.")


class AppPersonCardWithNews(AppPersonCard):
    """A person card with the articles that name them (asked for with ``news=1``). One person
    whatever the source (the operator, 2026-12-10): asked with news, a person only articles name has
    this card with no episodes. Without the ask, the card is :class:`AppPersonCard`: no articles
    listed, but counted in ``counts``, and a person only articles name still has a card (ADR-188:
    the Show news setting filters what is shown, never what exists; RFC-139 §6)."""

    articles: list[NewsItem] = Field(
        default_factory=list,
        description="The served news items whose KG names this person, not as their byline "
        "author, newest first; never a serveable-none item and never body text.",
    )
    article_count: int = Field(default=0, description="len(articles); episode_count is unchanged.")


class AppOrgCardWithNews(AppOrgCard):
    """An organisation card with the articles that name it (asked for with ``news=1``); see
    :class:`AppPersonCardWithNews`."""

    articles: list[NewsItem] = Field(
        default_factory=list,
        description="The served news items whose KG names this organisation (a publisher is named "
        "by its own articles), newest first; never a serveable-none item and never body text.",
    )
    article_count: int = Field(default=0, description="len(articles); episode_count is unchanged.")


class AppTopicCardWithNews(AppTopicCard):
    """A topic card with the articles about it (asked for with ``news=1``); see
    :class:`AppPersonCardWithNews`."""

    articles: list[NewsItem] = Field(
        default_factory=list,
        description="The served news items whose KG names this topic, newest first; never a "
        "serveable-none item and never body text.",
    )
    article_count: int = Field(default=0, description="len(articles); episode_count is unchanged.")


SearchHitModel.model_rebuild()
AppClusterCardWithNews.model_rebuild()
AppPersonCardWithNews.model_rebuild()
AppOrgCardWithNews.model_rebuild()
AppTopicCardWithNews.model_rebuild()
CorpusNodeEpisodesResponse.model_rebuild()


class CanonicalInsightMember(BaseModel):
    """One member of a canonical insight: an insight a surface may see, on a served episode, in
    its own words, with its first quotes (plan row 27)."""

    natural_id: str
    insight_type: str | None = None
    text: str | None = None
    similarity: float | None = None
    attributed: bool = False
    date_unverified: bool = Field(
        default=False,
        description=(
            "Batch 4 item A6: true when the year in the insight could not be matched to what its "
            "shown quotes say (label 'Date unverified')."
        ),
    )
    item_natural_id: str
    item_slug: str | None = None
    item_title: str | None = None
    item_published_at: str | None = None
    source_title: str | None = None
    quotes: list[dict[str, Any]] = Field(default_factory=list)
    quote_count: int = 0


class CanonicalInsightResponse(BaseModel):
    """``GET /api/canonical-insights/{canonical_id}``: one canonical insight of the published
    cluster build and its members. ``resolved_from`` is the asked id when it was a retired id a
    merge resolved to this one, else null."""

    canonical_id: str
    resolved_from: str | None = None
    insight_type: str | None = None
    representative: str
    member_count: int
    item_count: int
    speaker_count: int
    publisher_count: int
    first_published_at: str | None = None
    last_published_at: str | None = None
    members: list[CanonicalInsightMember] = Field(default_factory=list)
