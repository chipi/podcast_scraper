import { fetchWithTimeout } from './httpClient'
import { readApiErrorMessage } from './readApiErrorMessage'

/** One feed: URL string or object with `url` plus optional per-feed overrides. */
export type FeedApiEntry = string | Record<string, unknown>

export interface FeedContentTypeOption {
  name: string
  default_transport: string
  source_kind?: string
}

export interface FeedsList {
  path: string
  file_relpath: string
  feeds: FeedApiEntry[]
  /** Registered content types and transports a feed entry may name (absent on older servers). */
  content_types?: FeedContentTypeOption[]
  transports?: string[]
}

export async function getFeeds(corpusPath: string): Promise<FeedsList> {
  const q = new URLSearchParams({ path: corpusPath.trim() })
  const res = await fetchWithTimeout(`/api/feeds?${q}`, undefined, { timeoutDetail: 'feeds' })
  if (!res.ok) {
    throw new Error(await readApiErrorMessage(res))
  }
  return (await res.json()) as FeedsList
}

export async function putFeeds(corpusPath: string, feeds: FeedApiEntry[]): Promise<FeedsList> {
  const q = new URLSearchParams({ path: corpusPath.trim() })
  const res = await fetchWithTimeout(
    `/api/feeds?${q}`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ feeds }),
    },
    { timeoutDetail: 'feeds' },
  )
  if (!res.ok) {
    throw new Error(await readApiErrorMessage(res))
  }
  return (await res.json()) as FeedsList
}

/** Who sees a show (RFC-138): ``public`` for everyone, ``review`` for admins only. */
export type FeedAudience = 'public' | 'review'

export interface FeedAudienceChange {
  url: string
  before: FeedAudience | null
  after: FeedAudience
  items: number
  not_ingested: boolean
  revision_bumped: boolean
}

/** Publish or unpublish one feed: its spec entry, its rows and the listener caches together. */
export async function putFeedAudience(
  corpusPath: string,
  url: string,
  audience: FeedAudience,
): Promise<FeedAudienceChange> {
  const q = new URLSearchParams({ path: corpusPath.trim(), url })
  const res = await fetchWithTimeout(
    `/api/feeds/audience?${q}`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ audience }),
    },
    { timeoutDetail: 'feeds' },
  )
  if (!res.ok) {
    throw new Error(await readApiErrorMessage(res))
  }
  return (await res.json()) as FeedAudienceChange
}

/** The entry's stated audience, or null when it states none (a spec from before RFC-138). */
export function feedEntryAudience(entry: FeedApiEntry): FeedAudience | null {
  if (typeof entry === 'string' || !entry || typeof entry !== 'object') return null
  const a = (entry as Record<string, unknown>).audience
  return a === 'public' || a === 'review' ? a : null
}
