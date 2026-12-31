import { fetchWithTimeout } from './httpClient'

export type FactState = 'new' | 'shown' | 'right' | 'wrong' | 'refused'
export type FactWord = 'right' | 'wrong'

/** What an item says that one thing needs, with the words that say so. */
export interface Fact {
  id: number
  type: string
  from: string
  to: string
  held: 'now' | 'past' | 'ended' | null
  quote: string
  /** The text just before and after the quote. */
  before: string
  after: string
  speakers: string[]
  start_ms: number | null
  item: { id: string; title: string; slug: string; published_at: string | null }
  source: { id: string; title: string }
  method: string
  /** What the model that checked it said; `unsure` from a method that only proposes. */
  checker: FactWord | 'unsure'
  /** What a person said, if anyone did. */
  decided: FactWord | null
  reviewer: string | null
  reason: string | null
}

async function answer<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(detail.trim() || `HTTP ${res.status}`)
  }
  return (await res.json()) as T
}

export async function fetchFacts(ask: {
  state: FactState
  q?: string
  limit?: number
  offset?: number
}) {
  const params = new URLSearchParams({ state: ask.state })
  if (ask.q?.trim()) params.set('q', ask.q.trim())
  if (ask.limit) params.set('limit', String(ask.limit))
  if (ask.offset) params.set('offset', String(ask.offset))
  return answer<{ total: number; facts: Fact[] }>(
    await fetchWithTimeout(`/api/facts?${params.toString()}`),
  )
}

/** Keep a person's word on a fact; `null` takes the last one back. */
export async function decideFact(id: number, kind: FactWord | null) {
  return answer<{ id: number; decided: FactWord | null; reviewer: string | null }>(
    await fetchWithTimeout(`/api/facts/${id}/decision`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ kind }),
    }),
  )
}
