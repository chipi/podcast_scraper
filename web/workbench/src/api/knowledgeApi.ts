import { fetchWithTimeout } from './httpClient'

/** A dataset that states a thing or a link, with the release it says it in. */
export interface KnowledgeSource {
  origin: string
  dataset: string
  url: string | null
  version: string
  released_at: string | null
  licence: string | null
  licence_url: string | null
  credit: string | null
  condition?: string
  valid_from?: string
  valid_until?: string
}

export interface KnowledgeNode {
  id: string
  entity_type: string
  label: string
  retired: boolean
  props: Record<string, unknown>
  sources: KnowledgeSource[]
}

export interface KnowledgeEdge {
  type: string
  from: string
  to: string
  props: Record<string, unknown>
  sources: KnowledgeSource[]
}

export interface KnowledgeNeighbourhood {
  id: string
  nodes: KnowledgeNode[]
  edges: KnowledgeEdge[]
  /** Neighbours not sent, counted by link type, direction and kind. */
  left: KnowledgeLeft[]
}

export interface KnowledgeLeft {
  type: string
  way: 'in' | 'out'
  entity_type: string
  count: number
}

export interface KnowledgeFound {
  /** Nothing was found, and this is only spelled much like it. */
  guess?: boolean
  id: string
  entity_type: string
  label: string
  number: string | null
  retired: boolean
  datasets: string[]
}

export interface KnowledgeKind {
  name: string
  label: string
  plural: string
  definition: string
  is_not: string
  /** It happens, and can hurt somebody. */
  event?: boolean
}

export interface KnowledgeLinkType {
  name: string
  /** It leads from an event to what the event strikes. */
  strikes?: boolean
  label: string
  inverse_label: string
  definition: string
  is_not: string
}

export interface KnowledgeDataset {
  id: string
  title: string
  show: string
  relationships: number
  entity_types: Record<string, number>
  release: { version: string; released_at: string | null }
}

/** A link of a dataset with the words it rests on. */
export interface StatedFact {
  key: string
  type: string
  from: { id: string; label: string; entity_type: string }
  to: { id: string; label: string; entity_type: string }
  proof: unknown
  checked: string | null
  dataset: string
}

async function get<T>(path: string): Promise<T> {
  const res = await fetchWithTimeout(path)
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(detail.trim() || `HTTP ${res.status}`)
  }
  return (await res.json()) as T
}

export function fetchKnowledgeTypes() {
  return get<{ entity_types: KnowledgeKind[]; relationship_types: KnowledgeLinkType[] }>('/api/knowledge/types')
}

export function fetchKnowledgeDatasets() {
  return get<{ datasets: KnowledgeDataset[] }>('/api/knowledge/datasets')
}

export function findKnowledge(q: string, limit = 12) {
  const params = new URLSearchParams({ q, limit: String(limit) })
  return get<{ entities: KnowledgeFound[] }>(`/api/knowledge/entities?${params.toString()}`)
}

export function fetchKnowledgeThing(id: string) {
  const params = new URLSearchParams({ id })
  return get<KnowledgeNeighbourhood>(`/api/knowledge/entity?${params.toString()}`)
}

export function fetchStatedFacts(q: string, limit: number, offset: number) {
  const params = new URLSearchParams({ q, limit: String(limit), offset: String(offset) })
  return get<{ total: number; facts: StatedFact[] }>(`/api/knowledge/facts?${params.toString()}`)
}
