import { fetchWithTimeout } from './httpClient'

/** Who states a step of a finding's path, with the release it is stated in. */
export interface AssetStated {
  dataset: string
  version: string
  released_at: string | null
}

export interface AssetMatched {
  id: string
  label: string
  how: 'identifier' | 'picked'
}

/** An asset with the catalogue entry it means, or why it is not watched. */
export interface Asset {
  id: number
  /** Software that is run, a place of one's own (a "site"), or a whole country that is watched. */
  kind: 'software' | 'site' | 'area'
  name: string
  version: string
  cpe: string
  /** The package identifier (PURL) of a package, as given; empty when there is none. */
  purl: string
  note: string
  /** Of an area: whether an outline of its country is kept here, to tell a point inside it. */
  outline: boolean | null
  /** Of a place: its country's ISO 3166 code, and where it is when the person gave that. */
  country: string
  lat: number | null
  lon: number | null
  matched: AssetMatched | null
  /** The other catalogue entries it is held against: its package beside its product, say. */
  also_matched: string[]
  not_watched: string | null
}

export type FindingLevel =
  | 'affected_by_version'
  | 'version_unknown'
  | 'versions_not_stated'
  | 'check_by_hand'
  /** Of a place: an event whose source gives a point near it, or names its country and no more. */
  | 'near_stated_point'
  /** Of an area: an event whose source names no country and gives a point inside its outline. */
  | 'point_in_area'
  | 'in_named_country'
export type FindingStatus = 'affected' | 'not_affected' | 'fixed' | 'under_investigation'

/** Something a catalogue states that concerns an asset, with the path between them. */
export interface Finding {
  id: string
  asset: { id: number; name: string; version: string }
  matched: AssetMatched
  subject: {
    id: string
    label: string
    entity_type: string
    number: string | null
    known_on: string
    known_as: string
    action: string
    url: string | null
  }
  level: FindingLevel
  fixed_in: string[]
  /**
   * The ranges the source states, those that decide the level first. Each is bounds (`from`,
   * `from_excluding`, `to`, `to_excluding`), or `exact` (with `update`), or `any` (every version),
   * or `unstated` (no version); with `only_for` and `only_with` where it is stated under a condition.
   */
  stated_versions: Record<string, string>[]
  more_versions: number
  every_version: boolean
  /** What the source names beside the product, when it states the fault only together with it. */
  only_with: string[]
  /** The edition or platform the deciding ranges are stated for, when all of them are. */
  only_for: string[]
  /** Every deciding range has a condition and they share none: the ranges themselves say which. */
  conditions_vary: boolean
  /** The source states more ranges than are kept: what was cut may hold the version. */
  truncated: boolean
  /**
   * Of a place: the kilometres to the point the event's source gives (worked out here, not
   * stated), whether the source names the place's country, and within how many kilometres a
   * point counts as near.
   */
  distance_km: number | null
  /** Of an area: whether the point the event's source gives lies inside the country's outline. */
  inside_outline: boolean | null
  country_named: boolean | null
  watch_km: number | null
  worked_out: string
  path: { from: string; relationship: string; to: string; sources: AssetStated[] }[]
  status: { status: FindingStatus; justification: string; by: string; at: string } | null
}

export interface Findings {
  assets: Asset[]
  findings: Finding[]
  open: number
  /** Assets whose version is outside what a source states of their product, by what it is about. */
  outside: { asset: { id: number; name: string; version: string }; subject_id: string }[]
  /**
   * Events that a catalogue states of what a finding is about, in the catalogue's own word for the
   * relationship (a campaign "targets" a vulnerability); `through` is that finding's subject.
   */
  reached_by: {
    id: string
    label: string
    entity_type: string
    number: string | null
    known_on: string
    through: string
    relationship: string
    sources: AssetStated[]
  }[]
  not_affected_by_version: number
  /** Findings there would be of events that their sources say no longer matter. */
  over: number
}

export interface FileRead {
  read: number
  added: number
  there_already: number
  applied: boolean
}

async function answer<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = (await res.text()).trim()
    let said = body
    try {
      const detail = (JSON.parse(body) as { detail?: unknown }).detail
      if (typeof detail === 'string') said = detail
    } catch {
      // Not JSON: the text itself is the message.
    }
    throw new Error(said || `HTTP ${res.status}`)
  }
  return (res.status === 204 ? undefined : await res.json()) as T
}

function send(method: string, path: string, body?: unknown): Promise<Response> {
  return fetchWithTimeout(path, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
}

export async function fetchFindings() {
  return answer<Findings>(await fetchWithTimeout('/api/assets/findings'))
}

export async function addAsset(asset: {
  kind?: 'software' | 'site' | 'area'
  name: string
  version?: string
  cpe?: string
  note?: string
  country?: string
  lat?: number | null
  lon?: number | null
}) {
  return answer<{ id: number }>(await send('POST', '/api/assets', asset))
}

/** An event whose source gives a point, for the map. */
export interface EventOnMap {
  id: string
  label: string
  entity_type: string
  known_on: string
  lat: number
  lon: number
  /** Its source says it no longer matters. */
  over: boolean
}

/** Every event that gives a point, and the distance within which a point counts as near a place. */
export async function fetchMap() {
  return answer<{ events: EventOnMap[]; watch_km: number }>(await fetchWithTimeout('/api/assets/map'))
}

/**
 * The outlines of countries that the platform ships, by ISO 3166 code: polygons of rings of
 * [longitude, latitude]. Drawn here; no map service is asked.
 */
export async function fetchOutlines() {
  return answer<{ about: string; outlines: Record<string, [number, number][][][]> }>(
    await fetchWithTimeout('/api/assets/outlines'),
  )
}

export async function removeAsset(id: number) {
  return answer<void>(await send('DELETE', `/api/assets/${id}`))
}

export async function importAssets(text: string, apply: boolean) {
  return answer<FileRead>(await send('POST', '/api/assets/import', { text, apply }))
}

/** Say which catalogue entry an asset means; null to withdraw it. */
export async function matchAsset(id: number, entityId: string | null) {
  return answer<{ matched: boolean }>(await send('PUT', `/api/assets/${id}/match`, { entity_id: entityId }))
}

/** A person's answer to a finding; a null status takes it back. */
export async function setFindingStatus(
  assetId: number,
  subjectId: string,
  status: FindingStatus | null,
  justification = '',
) {
  return answer<{ status: string | null }>(
    await send('PUT', '/api/assets/findings/status', {
      asset_id: assetId,
      subject_id: subjectId,
      status,
      justification,
    }),
  )
}
