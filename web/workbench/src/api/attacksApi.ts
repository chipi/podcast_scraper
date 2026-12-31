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

export interface Attack {
  id: string
  label: string
  entity_type: string
  props: Record<string, unknown>
  /** Its core type: an event that happened, or a condition that entities have. */
  core: string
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
  }[]
  at_risk: AtRisk[]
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

async function answer<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(detail.trim() || `HTTP ${res.status}`)
  }
  return (await res.json()) as T
}

export async function fetchAttacks(ask: {
  q: string
  touching: boolean
  limit: number
  offset: number
}) {
  const params = new URLSearchParams({
    q: ask.q,
    touching: String(ask.touching),
    limit: String(ask.limit),
    offset: String(ask.offset),
  })
  return answer<{ total: number; attacks: AttackRow[] }>(
    await fetchWithTimeout(`/api/attacks?${params.toString()}`),
  )
}

export async function fetchAttack(id: string) {
  const params = new URLSearchParams({ id })
  return answer<Attack>(await fetchWithTimeout(`/api/attacks/one?${params.toString()}`))
}
