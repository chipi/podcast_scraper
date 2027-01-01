import { fetchWithTimeout } from './httpClient'
import type { KnowledgeSame, KnowledgeSource } from './knowledgeApi'

/** What somebody named: the entity itself, only who provides it, or only the kind it is of. */
export type RiskLevel = 'dependent' | 'provider' | 'kind'

/** A dataset that states something, with the release it says it in. */
export interface Stated {
  dataset: string
  version: string
  released_at: string | null
}

/** One step of the path an answer rests on: a relationship in its type's words, and who states it. */
export interface PathStep {
  from: string
  type: string
  relationship: string
  to: string
  sources: Stated[]
}

export interface AttackRow {
  id: string
  label: string
  entity_type: string
  number: string | null
  known_on: string
  struck: string[]
  at_risk: number
  maybe: number
}

export interface Words {
  quote: string
  document: string
  date: string
  url: string
}

export interface AtRisk {
  who: string
  who_id: string | null
  /** What the source says they depend on. */
  named: string
  level: RiskLevel
  struck: string
  words: Words[]
  impact: string
  /** From the one who depends to the event, step by step. */
  path: PathStep[]
}

export interface AlsoStated {
  type: string
  /** Read from the event, to the event, or the same both ways ("is related to"). */
  way: 'out' | 'in' | 'both'
  /** The relationship's words, read from the event. */
  label: string
  /** How many there are; `entities` holds the first of them. */
  count: number
  entities: {
    id: string
    label: string
    entity_type: string
    /** What the sources say of the relationship itself. */
    props: Record<string, unknown>
    sources: Stated[]
  }[]
}

export interface Attack {
  id: string
  label: string
  entity_type: string
  props: Record<string, unknown>
  /** Its core type: an event that happened, or a condition that entities have. */
  core: string
  /** The day whose releases were read, `YYYY-MM-DD`; null for the current ones. */
  as_of: string | null
  sources: KnowledgeSource[]
  /** The entities of other datasets it is one with. */
  same: KnowledgeSame[]
  known_on: string
  /** What `known_on` is the day of: "known since", "listed on" or "last seen". */
  known_as: string
  struck: {
    id: string
    label: string
    entity_type: string
    relationship: string
    sources: Stated[]
    proof: Words[]
    /** Who a source says provides it. */
    provided_by: { id: string; label: string; sources: Stated[] }[]
  }[]
  at_risk: AtRisk[]
  /**
   * What else its sources state of it: every relationship that no other part of the page reads,
   * by type and direction, in the type's own words. A module's type is shown here with no word
   * of it in this viewer.
   */
  stated?: AlsoStated[]
  by: string[]
  behind: { id: string; label: string; entity_type: string; sources: Stated[] }[]
  /** What it was done with, by entity type as the types are declared. */
  used: { label: string; names: string[] }[]
  /** How many ways of doing it its sources name. */
  ways: number
  measures: { id: string; label: string; against: number; sources: Stated[] }[]
  /** The served items whose text names an entity of the page, by the name alone. */
  mentioned: {
    count: number
    more: boolean
    items: { slug: string; title: string; content_type: string; published: string; names: string[] }[]
  }
  documented: {
    count: number
    documents: {
      id: string
      label: string
      entity_type: string
      published: string
      url: string | null
      sources: Stated[]
    }[]
  }
}

/** What the server says went wrong, in its own words where it gives them as `detail`. */
function said(body: string): string {
  try {
    const detail = (JSON.parse(body) as { detail?: unknown }).detail
    if (typeof detail === 'string') return detail
  } catch {
    // Not JSON: the text itself is the message.
  }
  return body
}

async function answer<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = (await res.text()).trim()
    throw new Error(said(body) || `HTTP ${res.status}`)
  }
  return (await res.json()) as T
}

export async function fetchAttacks(ask: {
  q: string
  touching: boolean
  limit: number
  offset: number
  /** A day, `YYYY-MM-DD`: as the catalogues stood then. Empty for now. */
  asOf?: string
}) {
  const params = new URLSearchParams({
    q: ask.q,
    touching: String(ask.touching),
    limit: String(ask.limit),
    offset: String(ask.offset),
  })
  if (ask.asOf) params.set('as_of', ask.asOf)
  return answer<{ total: number; attacks: AttackRow[] }>(
    await fetchWithTimeout(`/api/attacks?${params.toString()}`),
  )
}

export async function fetchAttack(id: string, asOf = '') {
  const params = new URLSearchParams({ id })
  if (asOf) params.set('as_of', asOf)
  return answer<Attack>(await fetchWithTimeout(`/api/attacks/one?${params.toString()}`))
}
