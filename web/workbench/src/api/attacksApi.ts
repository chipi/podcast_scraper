import { fetchWithTimeout } from './httpClient'
import type { KnowledgeSource } from './knowledgeApi'

export type NameWord = 'same' | 'different'
/** What somebody named: the struck thing, only its maker, or only the kind of thing. */
export type RiskLevel = 'product' | 'maker' | 'kind'

export interface AttackRow {
  id: string
  label: string
  kind: string
  number: string | null
  known_on: string
  struck: string[]
  at_risk: number
  maybe: number
  unclear: number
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
  named: string
  name_key: string
  target: string
  level: RiskLevel
  sure: boolean
  decided: NameWord | null
  struck: string
  words: Words[]
  impact: string
}

export interface Attack {
  id: string
  label: string
  kind: string
  props: Record<string, unknown>
  sources: KnowledgeSource[]
  known_on: string
  struck: { label: string; proof: Words[] }[]
  at_risk: AtRisk[]
  by: string[]
  /** What it was done with, by kind of thing as the kinds are declared. */
  used: { kind: string; names: string[] }[]
  measures: { label: string; against: number }[]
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

/** Keep a person's word on what a name means; `null` takes the last one back. */
export async function decideName(name: string, target: string, kind: NameWord | null) {
  return answer<{ decided: NameWord | null }>(
    await fetchWithTimeout('/api/attacks/names', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, target, kind }),
    }),
  )
}
