import type { KnowledgeProperty } from '../knowledge/properties'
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

/** Another dataset's entity that is this one, and why they are joined. */
export interface KnowledgeSame {
  id: string
  label: string
  entity_type: string
  props: Record<string, unknown>
  datasets: string[]
  why: { with: string; rule: 'number' | 'name' | 'person' | 'declared' | 'checked' | string; basis: string }[]
}

export interface KnowledgeNode {
  id: string
  entity_type: string
  label: string
  retired: boolean
  props: Record<string, unknown>
  sources: KnowledgeSource[]
  /** The entities of other datasets it is one with; their sources are among `sources`. */
  same?: KnowledgeSame[]
}

export interface KnowledgeEdge {
  type: string
  from: string
  to: string
  props: Record<string, unknown>
  sources: KnowledgeSource[]
  /** A rule derived it; no dataset states it. */
  derived?: true
}

export interface KnowledgeNeighbourhood {
  /** The entity as it is shown: another id than was asked for when that one is joined to it. */
  id: string
  asked?: string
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

/** The icon of a look: by its form, the drawing itself or the hash its file is asked for by. */
export interface KnowledgeIcon {
  /** `whole`: complete in itself. `lines`: drawn in white on the kind's colour. `on_disc`: laid on a disc. */
  form: string
  media: string
  sha: string
  /** For `on_disc`: the middle of the drawing. */
  disc?: string
  /** The drawing, when it is one: the viewer colours it. */
  svg?: string
  /** Whose picture it is and under which licence: said where the icon is shown. */
  credit?: string
}

/** How the entities of a type are drawn, as the module that brings the type declares it. */
export interface KnowledgeLook {
  colour?: string
  border?: string
  shape?: string
  size?: number
  icon?: KnowledgeIcon
}

export interface KnowledgeKind {
  name: string
  label: string
  plural: string
  definition: string
  is_not: string
  /** It happens, and can hurt somebody. */
  event?: boolean
  /** What a source may say of an entity of this type, as its module and the core declare it. */
  properties?: KnowledgeProperty[]
  look?: KnowledgeLook | null
}

export interface KnowledgeLinkType {
  name: string
  /** It leads from an event to what the event strikes. */
  strikes?: boolean
  label: string
  inverse_label: string
  definition: string
  is_not: string
  /** What a source may say of a relationship of this type. */
  properties?: KnowledgeProperty[]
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
  return get<{
    entity_types: KnowledgeKind[]
    relationship_types: KnowledgeLinkType[]
    /** The look of an entity by the beginning of its id, the longest beginning first. */
    looks_by_id?: ({ id_prefix: string } & KnowledgeLook)[]
  }>('/api/knowledge/types')
}

export function fetchKnowledgeDatasets() {
  return get<{ datasets: KnowledgeDataset[] }>('/api/knowledge/datasets')
}

export function findKnowledge(q: string, limit = 12, entityType = '') {
  const params = new URLSearchParams({ q, limit: String(limit) })
  if (entityType) params.set('entity_type', entityType)
  return get<{ entities: KnowledgeFound[] }>(`/api/knowledge/entities?${params.toString()}`)
}

/** The catalogued entities that an entity found in a text may be: a suggestion, not a join. */
export function fetchKnowledgePossibly(id: string) {
  const params = new URLSearchParams({ id })
  return get<{ entities: Omit<KnowledgeFound, 'number' | 'retired'>[] }>(
    `/api/knowledge/possibly?${params.toString()}`,
  )
}

/** The graph engine's answer for one catalogued entity (`slice.reference`, format `graph-slice/1`). */
export interface ReferenceSlice {
  /** The entity as it is shown; null when no dataset that may be shown states what was asked. */
  seed: string | null
  unknown_seeds: string[]
  nodes: (Omit<KnowledgeNode, 'props'> & { type: string; properties: Record<string, unknown> })[]
  edges: (Omit<KnowledgeEdge, 'props'> & { class: string; weight: number; properties: Record<string, unknown> })[]
  truncated: { reasons: string[]; groups_left: KnowledgeLeft[] }
}

/** A slice of the reference layer as the entity, its neighbours and what is stated between them. */
export function neighbourhoodOf(slice: ReferenceSlice, asked: string): KnowledgeNeighbourhood {
  if (slice.seed === null) throw new Error('no dataset that may be shown states this')
  return {
    id: slice.seed,
    asked,
    nodes: slice.nodes.map(({ type: _type, properties, ...n }) => ({ ...n, props: properties })),
    edges: slice.edges.map(({ class: kind, weight: _weight, properties, ...e }) => ({
      ...e,
      props: properties,
      ...(kind === 'derived' ? { derived: true as const } : {}),
    })),
    left: slice.truncated.groups_left,
  }
}

/**
 * One catalogued entity with its neighbours, read from the graph engine's reference layer: the
 * same graph API that serves episodes and articles, so that there is one graph and not two. With
 * `derived`, also what a rule of the ontology derives for it, as edges marked so.
 */
export async function fetchKnowledgeThing(id: string, opts: { derived?: boolean } = {}) {
  const params = new URLSearchParams({ node: id })
  // What a rule derives for it, worked out by the layer and not here.
  if (opts.derived) params.set('with', 'derived')
  return neighbourhoodOf(await get<ReferenceSlice>(`/api/graph/presets/slice.reference?${params.toString()}`), id)
}

export function fetchStatedFacts(q: string, limit: number, offset: number) {
  const params = new URLSearchParams({ q, limit: String(limit), offset: String(offset) })
  return get<{ total: number; facts: StatedFact[] }>(`/api/knowledge/facts?${params.toString()}`)
}
