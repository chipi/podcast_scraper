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
  name: string
  version: string
  cpe: string
  note: string
  matched: AssetMatched | null
  not_watched: string | null
}

export type FindingLevel = 'affected_by_version' | 'version_unknown' | 'versions_not_stated' | 'check_by_hand'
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

export async function addAsset(asset: { name: string; version: string; cpe: string; note: string }) {
  return answer<{ id: number }>(await send('POST', '/api/assets', asset))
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
