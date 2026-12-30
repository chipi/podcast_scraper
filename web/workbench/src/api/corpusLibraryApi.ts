import type { CilDigestTopicPill } from './digestApi'
import type { NewsItem } from './searchApi'
import { dedupeInFlight } from './inFlightDedupe'
import { fetchWithTimeout } from './httpClient'

function raiseCorpusHttpError(res: Response, bodyText: string): never {
  if (res.status === 404) {
    throw new Error(
      'Corpus Library endpoint not found (404). Restart the viewer API from a current checkout (pip install -e ".[dev]", then make serve-api or podcast serve). Ensure Vite proxies /api to that process (default port 8000).',
    )
  }
  throw new Error(bodyText || `HTTP ${res.status}`)
}

/** RFC-138 §6.1: an item's audience, and the filter that narrows an admin's list by it. */
export type Audience = 'public' | 'review'
export type AudienceFilter = 'all' | Audience

export type CorpusFeedItem = {
  feed_id: string
  /** RFC-138 §6.1: `review` while the show is in review; sent to an admin only. */
  audience?: Audience | null
  /** KG's id for the show: ``podcast:`` + the slug of ``feed_id`` (GI 4.0 R3b); omitted by older servers. */
  source_id?: string | null
  display_title: string | null
  /** The show's name as published when ``display_title`` is its English (#2776); omitted for an English show. */
  title_original?: string | null
  episode_count: number
  image_url?: string | null
  /** Verified corpus-relative path when feed art was downloaded (Phase 4). */
  image_local_relpath?: string | null
  rss_url?: string | null
  description?: string | null
  /** The show's description as published when ``description`` is its English (#2776); omitted for an English show. */
  description_original?: string | null
  /** Feed language as a normalized primary subtag ('en'), or null when unknown (#2176). */
  language?: string | null
  /** The show's Podcasting 2.0 tags (RFC-136); null when none are stored. */
  podcast_ns?: { elements: PodcastNsElement[]; fields: Record<string, unknown> } | null
  /** RFC-136: per item tag, how many of the show's episodes carry it. */
  podcast_ns_episode_tags?: Record<string, number>
}

/** One ``podcast:`` element as the feed gave it (RFC-136). */
export type PodcastNsElement = {
  tag: string
  attrs: Record<string, string>
  text: string | null
  children: PodcastNsElement[]
}

export type CorpusFeedsResponse = {
  path: string
  feeds: CorpusFeedItem[]
}

export type CorpusEpisodeListItem = {
  metadata_relative_path: string
  feed_id: string
  /** RFC-138 §6.1: `review` while the show is in review; sent to an admin only. */
  audience?: Audience | null
  /** KG's id for the row's show (GI 4.0 R3b); omitted by older servers. */
  source_id?: string | null
  /** Feed title from episode metadata when present (omitted on older APIs). */
  feed_display_title?: string | null
  feed_rss_url?: string | null
  feed_description?: string | null
  /** Summary-derived topic pills (from bullets; capped server-side). */
  topics?: string[]
  /** Same fields as digest rows — list summary line when `summary_preview` is empty. */
  summary_title?: string | null
  /** Up to four bullets (digest parity; prefer for topic pills when present). */
  summary_bullets_preview?: string[]
  /** Server recap for list rows (full text; UI wraps). When empty, client composes title + bullets. */
  summary_preview?: string | null
  episode_id: string | null
  episode_title: string
  /** A translated item's source texts, beside their English (#2776); left out for English ones. */
  episode_title_original?: string | null
  feed_display_title_original?: string | null
  feed_description_original?: string | null
  publish_date: string | null
  published_at?: string | null
  feed_image_url?: string | null
  episode_image_url?: string | null
  duration_seconds?: number | null
  episode_number?: number | null
  feed_image_local_relpath?: string | null
  episode_image_local_relpath?: string | null
  cil_digest_topics?: CilDigestTopicPill[]
  gi_relative_path?: string
  kg_relative_path?: string
  has_gi?: boolean
  has_kg?: boolean
}

export type CorpusEpisodesResponse = {
  path: string
  feed_id: string | null
  items: CorpusEpisodeListItem[]
  next_cursor: string | null
  /**
   * Cumulative-unique total episode count matching the current filter set
   * (independent of pagination). Added in v2.6.1 hotfix (#818). Pre-v2.6.1
   * servers omit the field; default to 0 so callers can render gracefully.
   */
  total?: number
}

/**
 * #656 Stage B: per-episode bridge ``{gi_only, kg_only, both}`` identity
 * partition counts, computed server-side from ``bridge.json``. ``null``
 * when the bridge file is missing or unreadable (and on pre-#654 runs
 * where the partition was mechanically `both = 10 × episode_count`).
 */
export type BridgePartitionSummary = {
  gi_only: number
  kg_only: number
  both: number
  total: number
}

export type CorpusEpisodeDetailResponse = {
  /** The source's title, for an item that is not a podcast episode. */
  feed_display_title?: string
  /** Omitted for a podcast episode. */
  content_type?: string
  path: string
  metadata_relative_path: string
  feed_id: string
  feed_rss_url?: string | null
  feed_description?: string | null
  episode_id: string | null
  episode_title: string
  /** A translated item's source texts, beside their English (#2776); left out for English ones. */
  episode_title_original?: string | null
  /** The description as served: the English when the translation kept one, else the feed's. */
  episode_description?: string | null
  episode_description_original?: string | null
  podcast_title_original?: string | null
  podcast_description_original?: string | null
  publish_date: string | null
  published_at?: string | null
  summary_title: string | null
  summary_bullets: string[]
  summary_text: string | null
  gi_relative_path: string
  kg_relative_path: string
  bridge_relative_path?: string
  has_gi: boolean
  has_kg: boolean
  has_bridge?: boolean
  feed_image_url?: string | null
  episode_image_url?: string | null
  duration_seconds?: number | null
  episode_number?: number | null
  feed_image_local_relpath?: string | null
  episode_image_local_relpath?: string | null
  cil_digest_topics?: CilDigestTopicPill[]
  /** Corpus-root-relative transcript file path from
   *  ``metadata.content.transcript_file_path``; ``null`` on summary-only
   *  ingests. Client uses this to build a "View transcript" launcher on
   *  ``EpisodeDetailPanel`` (opens via ``GET /api/corpus/text-file``). */
  transcript_relative_path?: string | null
  /** A translated episode's transcript in its own language (``<stem>.<lang>.txt``), opened the
   *  same way; ``null`` for an episode served in one language (Studio walk S2). */
  transcript_original_relative_path?: string | null
  /** The episode's enclosure, as the feed gives it (``content.media_url`` / rows ``type_attrs``). */
  audio_url?: string | null
  /** The run's persisted audio, corpus-relative, only while the file is on disk. */
  audio_relative_path?: string | null
  bridge_partition?: BridgePartitionSummary | null
}

export async function fetchCorpusFeeds(
  corpusPath: string,
  options: { audience?: AudienceFilter } = {},
): Promise<CorpusFeedsResponse> {
  const q = new URLSearchParams({ path: corpusPath.trim() })
  if (options.audience && options.audience !== 'all') q.set('audience', options.audience)
  const qs = q.toString()
  return dedupeInFlight(`GET|/api/corpus/feeds?${qs}`, async () => {
    const res = await fetchWithTimeout(`/api/corpus/feeds?${qs}`)
    if (!res.ok) {
      const t = await res.text()
      raiseCorpusHttpError(res, t)
    }
    const body = (await res.json()) as CorpusFeedsResponse
    // Defensive: guarantee `feeds` is an array even if the payload omits it
    // (malformed/partial response) so consumers never crash on feeds.length/.find.
    return { ...body, feeds: body.feeds ?? [] }
  })
}

export type FeedSignalTopic = {
  topic_id: string
  label: string
  episode_count: number
}

export type FeedSignalPerson = {
  person_id: string
  name: string
  episode_count: number
}

export type FeedSignalStoryline = {
  /**
   * The graph compound id (`thc:…`). Label-derived and therefore UNSTABLE — it is not a routable
   * node in a loaded artifact graph. Use `anchor_topic_id` to open the chip; this is for display
   * and keying only.
   */
  storyline_id: string
  label: string
  topic_count: number
  /**
   * A member topic actually present in this show — the click target (#2115).
   *
   * Added to the backend because routing on `storyline_id` opens a node that may not exist in the
   * loaded graph. The player consumes it and disables the chip when it is absent; the viewer was
   * still navigating on `storyline_id` (cross-surface review 2026-09-18).
   */
  anchor_topic_id?: string | null
}

export type FeedSignalTrend = {
  topic_id: string
  label: string
  /** Acceleration ratio — what the chip DISPLAYS ("2.5×"). Not the sort key. */
  velocity: number
  /** #1931 — the server's sort key (recency-decayed volume x week-spread). Carried so a client
   *  that re-orders these rows cannot silently re-rank on the ratio instead. */
  trend_score?: number
  episode_count: number
}

export type FeedGroundingSummary = {
  grounded_insights: number
  total_insights: number
  rate: number
  /** Episodes with grounding data. Was `people_count` until #1927 — the metric moved off
   *  per-person because an ungrounded insight has no speaker to attribute it to, so every
   *  person scored exactly 1.0. */
  episode_count: number
}

/**
 * Show-level aggregate signals (UXS-015 / RFC-104): the show's most-covered
 * topics + most-featured people (counted across its episode KGs), plus
 * corpus-scope enrichment projected onto the show — recurring guests, dominant
 * themes, trending topics, a pooled grounding score and topic-pair connectivity
 * (``GET /api/corpus/feed-signals``). Diarization placeholders are filtered out;
 * every enrichment fold is best-effort (empty/null when the envelope is absent).
 */
export type CorpusFeedSignalsResponse = {
  path: string
  feed_id: string
  episode_count: number
  top_topics: FeedSignalTopic[]
  key_people: FeedSignalPerson[]
  recurring_guests: FeedSignalPerson[]
  dominant_storylines: FeedSignalStoryline[]
  trending_topics: FeedSignalTrend[]
  grounding: FeedGroundingSummary | null
  /** #1932 — how often this show returns to the same topic PAIR. Operator-only by design:
   *  it measures the corpus, not the show, and a listener would read a low rate as a quality
   *  verdict when narrative journalism scoring low is that format working as intended. */
  connectivity: FeedConnectivity | null
}

/** A topic pair this show keeps coming back to (#1932). */
export type FeedRecurringPair = {
  topic_a_id: string
  topic_b_id: string
  topic_a_label: string
  topic_b_label: string
  episode_count: number
}

export type FeedConnectivity = {
  recurring_pairs: number
  /** recurring_pairs / episodes_scanned — the only cross-show comparable; raw counts scale
   *  with how many episodes we happen to have ingested. */
  recurring_pair_rate: number
  episodes_scanned: number
  top_recurring_pairs: FeedRecurringPair[]
}

export async function fetchFeedSignals(
  corpusPath: string,
  feedId: string,
  topK?: number,
): Promise<CorpusFeedSignalsResponse> {
  const q = new URLSearchParams({ path: corpusPath.trim(), feed_id: feedId })
  if (topK != null) q.set('top_k', String(topK))
  const qs = q.toString()
  return dedupeInFlight(`GET|/api/corpus/feed-signals?${qs}`, async () => {
    const res = await fetchWithTimeout(`/api/corpus/feed-signals?${qs}`)
    if (!res.ok) {
      const t = await res.text()
      raiseCorpusHttpError(res, t)
    }
    return (await res.json()) as CorpusFeedSignalsResponse
  })
}

export type FetchEpisodesOptions = {
  /** A catalogued content type to list in place of podcast episodes. */
  contentType?: string
  /** When set (including empty string for ungrouped episodes), filters by ``feed_id``. */
  feedId?: string
  /** RFC-138 §6.1: narrow an admin's list to the shows in review or the published ones. */
  audience?: AudienceFilter
  q?: string
  /** Case-insensitive match on summary title or any summary bullet. */
  topicQ?: string
  /** When true, only episodes with at least one CIL topic in a corpus topic cluster (bridge + topic_clusters.json). */
  topicClusterOnly?: boolean
  since?: string
  /** Publish date on/before this ``YYYY-MM-DD`` (inclusive). */
  until?: string
  /** When false, only episodes missing a KG artifact. */
  hasKg?: boolean
  /** Extra query parameters (a build's own filters); they never override the ones above. */
  extraParams?: Record<string, string>
  /** Publish-date order: ``newest`` (default) or ``oldest``. */
  sort?: 'newest' | 'oldest'
  /** When true, ask the server to populate cil_digest_topics per row (digest-parity pills). */
  withCilTopics?: boolean
  limit?: number
  cursor?: string | null
}

export async function fetchCorpusEpisodes(
  corpusPath: string,
  options: FetchEpisodesOptions = {},
): Promise<CorpusEpisodesResponse> {
  const q = new URLSearchParams({ path: corpusPath.trim() })
  if (options.contentType) q.set('content_type', options.contentType)
  if (options.feedId !== undefined) {
    q.set('feed_id', options.feedId)
  }
  if (options.audience && options.audience !== 'all') q.set('audience', options.audience)
  if (options.q?.trim()) q.set('q', options.q.trim())
  if (options.topicQ?.trim()) q.set('topic_q', options.topicQ.trim())
  if (options.topicClusterOnly) q.set('topic_cluster_only', 'true')
  if (options.since?.trim()) q.set('since', options.since.trim())
  if (options.until?.trim()) q.set('until', options.until.trim())
  if (options.hasKg === true) q.set('has_kg', 'true')
  if (options.hasKg === false) q.set('has_kg', 'false')
  for (const [k, v] of Object.entries(options.extraParams ?? {})) {
    if (!q.has(k)) q.set(k, v)
  }
  if (options.sort) q.set('sort', options.sort)
  if (options.withCilTopics) q.set('with_cil_topics', 'true')
  if (options.limit != null) q.set('limit', String(options.limit))
  if (options.cursor) q.set('cursor', options.cursor)
  const qs = q.toString()
  return dedupeInFlight(`GET|/api/corpus/episodes?${qs}`, async () => {
    const res = await fetchWithTimeout(`/api/corpus/episodes?${qs}`)
    if (!res.ok) {
      const t = await res.text()
      raiseCorpusHttpError(res, t)
    }
    const body = (await res.json()) as CorpusEpisodesResponse
    // Defensive: guarantee `items` is an array even if the payload omits it,
    // so `episodes.value = body.items` never becomes undefined (→ .length crash).
    return { ...body, items: body.items ?? [] }
  })
}

export async function fetchCorpusEpisodeDetail(
  corpusPath: string,
  metadataRelpath: string,
): Promise<CorpusEpisodeDetailResponse> {
  const q = new URLSearchParams({
    path: corpusPath.trim(),
    metadata_relpath: metadataRelpath,
  })
  const qs = q.toString()
  return dedupeInFlight(`GET|/api/corpus/episodes/detail?${qs}`, async () => {
    const res = await fetchWithTimeout(`/api/corpus/episodes/detail?${qs}`)
    if (!res.ok) {
      const t = await res.text()
      raiseCorpusHttpError(res, t)
    }
    return (await res.json()) as CorpusEpisodeDetailResponse
  })
}

export type CorpusSimilarEpisodeItem = {
  score: number
  feed_id: string
  episode_id: string | null
  episode_title: string
  metadata_relative_path: string | null
  publish_date: string | null
  published_at?: string | null
  doc_type: string | null
  snippet: string
  feed_image_url?: string | null
  episode_image_url?: string | null
  duration_seconds?: number | null
  episode_number?: number | null
  feed_image_local_relpath?: string | null
  episode_image_local_relpath?: string | null
}

export type CorpusSimilarEpisodesResponse = {
  path: string
  source_metadata_relative_path: string
  query_used: string
  items: CorpusSimilarEpisodeItem[]
  error: string | null
  detail: string | null
}

export type FetchSimilarOptions = {
  topK?: number
}

export async function fetchCorpusSimilarEpisodes(
  corpusPath: string,
  metadataRelpath: string,
  options: FetchSimilarOptions = {},
): Promise<CorpusSimilarEpisodesResponse> {
  const q = new URLSearchParams({
    path: corpusPath.trim(),
    metadata_relpath: metadataRelpath,
  })
  if (options.topK != null) {
    q.set('top_k', String(options.topK))
  }
  const qs = q.toString()
  return dedupeInFlight(`GET|/api/corpus/episodes/similar?${qs}`, async () => {
    const res = await fetchWithTimeout(`/api/corpus/episodes/similar?${qs}`)
    if (!res.ok) {
      const t = await res.text()
      raiseCorpusHttpError(res, t)
    }
    return (await res.json()) as CorpusSimilarEpisodesResponse
  })
}

export type CorpusResolvedEpisodeArtifact = {
  episode_id: string
  publish_date: string | null
  published_at?: string | null
  gi_relative_path: string | null
  kg_relative_path: string | null
  bridge_relative_path: string | null
}

export type CorpusResolveEpisodesResponse = {
  path: string
  resolved: CorpusResolvedEpisodeArtifact[]
  missing_episode_ids: string[]
}

export async function fetchResolveEpisodeArtifacts(
  corpusPath: string,
  episodeIds: string[],
): Promise<CorpusResolveEpisodesResponse> {
  const root = corpusPath.trim()
  if (!root) {
    throw new Error('Corpus path is required')
  }
  const ids = episodeIds.map((e) => String(e).trim()).filter(Boolean)
  if (ids.length === 0) {
    throw new Error('At least one episode id is required')
  }
  const res = await fetchWithTimeout('/api/corpus/resolve-episode-artifacts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: root, episode_ids: ids }),
  })
  if (!res.ok) {
    const t = await res.text()
    raiseCorpusHttpError(res, t)
  }
  return (await res.json()) as CorpusResolveEpisodesResponse
}

export type CorpusNodeEpisodeItem = {
  /** Omitted for a podcast episode. */
  content_type?: string
  gi_relative_path: string
  kg_relative_path: string
  bridge_relative_path: string
  episode_id?: string | null
  /** From the catalog row (the server joins it), for listing the episode in a rail. */
  episode_title?: string | null
  feed_id?: string | null
  feed_title?: string | null
  publish_date?: string | null
  published_at?: string | null
  metadata_relative_path?: string | null
}

export type CorpusNodeEpisodesResponse = {
  path: string
  node_id: string
  episodes: CorpusNodeEpisodeItem[]
  /** News items whose KG names the node (asked with ``contentTypes`` incl. ``news_article``). */
  news_items?: NewsItem[]
  truncated: boolean
  total_matched: number | null
}

/** Default max episodes for cross-episode graph expand (viewer → ``POST /api/corpus/node-episodes``). */
export const GRAPH_NODE_EPISODES_EXPAND_MAX = 2048

/**
 * ``signal`` aborts the request (the expand-hint probes, when their wave is superseded); a request
 * with a signal is never shared with another caller's, so aborting it cancels only its own.
 */
export async function fetchNodeEpisodes(
  corpusPath: string,
  nodeId: string,
  maxEpisodes?: number | null,
  contentTypes?: string[],
  signal?: AbortSignal,
): Promise<CorpusNodeEpisodesResponse> {
  const root = corpusPath.trim()
  if (!root) {
    throw new Error('Corpus path is required')
  }
  const id = nodeId.trim()
  if (!id) {
    throw new Error('node_id is required')
  }
  const body: Record<string, unknown> = { path: root, node_id: id }
  if (maxEpisodes != null && maxEpisodes > 0) {
    body.max_episodes = maxEpisodes
  }
  if (contentTypes?.length) {
    body.content_types = contentTypes
  }
  const request = async (): Promise<CorpusNodeEpisodesResponse> => {
    const res = await fetchWithTimeout('/api/corpus/node-episodes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    })
    if (!res.ok) {
      const t = await res.text()
      raiseCorpusHttpError(res, t)
    }
    return (await res.json()) as CorpusNodeEpisodesResponse
  }
  if (signal) return request()
  const capKey = maxEpisodes != null && maxEpisodes > 0 ? String(maxEpisodes) : 'all'
  const typesKey = contentTypes?.length ? contentTypes.join(',') : 'podcast'
  return dedupeInFlight(`POST|/api/corpus/node-episodes|${root}|${id}|${capKey}|${typesKey}`, request)
}
