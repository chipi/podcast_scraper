import { defineStore } from 'pinia'
import { computed, ref, shallowRef } from 'vue'
import {
  fetchKnowledgeDatasets,
  fetchKnowledgeThing,
  fetchKnowledgeTypes,
  type KnowledgeDataset,
  type KnowledgeEdge,
  type KnowledgeKind,
  type KnowledgeLeft,
  type KnowledgeLinkType,
  type KnowledgeNeighbourhood,
  type KnowledgeNode,
} from '../api/knowledgeApi'
import { HINTS, learnKinds, LINK_LAYOUT, LOOKS } from '../knowledge/kinds'
import type { KnowledgeProperty } from '../knowledge/properties'
import type { ParsedArtifact } from '../types/artifact'
import { canonicalArtifactEdgeType, unionParsedArtifacts } from '../utils/parsing'
import { StaleGeneration } from '../utils/staleGeneration'

/** The words a link rests on, and where they stand. */
export interface KnowledgeProof {
  quote: string
  document: string
  date: string
  url: string
}

export interface KnowledgeFact {
  link: string
  other: KnowledgeNode
  proof: KnowledgeProof[]
  checked: string
}

export function proofOf(props: Record<string, unknown>): KnowledgeProof[] {
  if (!Array.isArray(props.proof)) return []
  const word = (v: unknown) => (typeof v === 'string' ? v : '')
  return props.proof
    .filter((p): p is Record<string, unknown> => !!p && typeof p === 'object')
    .map((p) => ({
      quote: word(p.quote),
      document: word(p.document),
      date: word(p.date),
      url: word(p.url),
    }))
    .filter((p) => p.quote)
}

/**
 * Things datasets state, opened on the graph one neighbourhood at a time. They belong to no item, so
 * no artifact file holds them: they are kept here, apart from the artifacts store (which rebuilds
 * itself from its selected files on every load), and joined to the drawn graph by `drawn`.
 */
export const useKnowledgeStore = defineStore('knowledge', () => {
  const datasets = ref<KnowledgeDataset[]>([])
  const kinds = ref<Record<string, KnowledgeKind>>({})
  const linkTypes = ref<Record<string, KnowledgeLinkType>>({})
  const nodes = shallowRef<ReadonlyMap<string, KnowledgeNode>>(new Map())
  const edges = shallowRef<ReadonlyMap<string, KnowledgeEdge>>(new Map())
  /** Neighbours the server held back, by the thing that was opened. */
  const left = shallowRef<ReadonlyMap<string, KnowledgeLeft[]>>(new Map())
  const focusId = ref<string | null>(null)
  /** Counts the times the looks were learned: what is drawn by them is drawn again. */
  const looksVersion = ref(0)
  const withCorpus = ref(false)
  const loading = ref(false)
  const error = ref<string | null>(null)
  const gate = new StaleGeneration()

  /** Whether any dataset may be shown: without one, nothing of this appears. */
  const available = computed(() =>
    datasets.value.some((d) => d.show === 'yes' || d.show === 'conditional'),
  )
  const isOpen = computed(() => nodes.value.size > 0)

  /** Reads what is loaded; a server without these routes or without datasets leaves it empty. */
  async function hydrate(): Promise<void> {
    try {
      const [types, held] = await Promise.all([fetchKnowledgeTypes(), fetchKnowledgeDatasets()])
      kinds.value = Object.fromEntries((types.entity_types ?? []).map((k) => [k.name, k]))
      linkTypes.value = Object.fromEntries((types.relationship_types ?? []).map((l) => [l.name, l]))
      for (const l of types.relationship_types ?? []) {
        LINK_LAYOUT[canonicalArtifactEdgeType(l.name)] = { length: 170, elasticity: 60 }
      }
      learnKinds(types.entity_types ?? [], types.looks_by_id ?? [])
      looksVersion.value += 1
      // A server that answers without the lists has nothing loaded.
      datasets.value = held.datasets ?? []
    } catch {
      datasets.value = []
    }
  }

  function kindLabel(kind: string): string {
    return kinds.value[kind]?.label ?? LOOKS[kind]?.label ?? kind
  }

  function kindPlural(kind: string): string {
    return (kinds.value[kind]?.plural ?? kindLabel(kind)).toLowerCase()
  }

  /** The properties an entity type or a relationship type declares, with the core's. */
  function propertiesOf(type: string): readonly KnowledgeProperty[] {
    return kinds.value[type]?.properties ?? linkTypes.value[type]?.properties ?? []
  }

  function linkLabel(type: string, inverse = false): string {
    const t = linkTypes.value[type]
    return (inverse ? t?.inverse_label : t?.label) ?? type
  }

  /** The links of an open thing whose source gives the words they rest on, each with its proof. */
  function facts(id: string): KnowledgeFact[] {
    const out: KnowledgeFact[] = []
    for (const e of edges.value.values()) {
      if (e.from !== id && e.to !== id) continue
      const proof = proofOf(e.props)
      const other = nodes.value.get(e.from === id ? e.to : e.from)
      if (!proof.length || !other) continue
      const checked = typeof e.props.checked === 'string' ? e.props.checked : ''
      out.push({ link: linkLabel(e.type, e.to === id), other, proof, checked })
    }
    return out.sort((a, b) => a.other.label.localeCompare(b.other.label))
  }

  function has(id: string): boolean {
    return nodes.value.has(id)
  }

  /**
   * Opens `id` with its neighbours: alone, or added to what is already open. With `derived`, also
   * with what a rule derives for it, which the graph's reference layer works out: the closest
   * `derived` of those potentially affected, each as a line of its own kind.
   */
  async function open(id: string, opts: { add?: boolean; derived?: number } = {}): Promise<boolean> {
    const seq = gate.bump()
    loading.value = true
    error.value = null
    try {
      const got = closest(await fetchKnowledgeThing(id, { derived: Boolean(opts.derived) }), opts.derived ?? 0)
      if (gate.isStale(seq)) return false
      const nextNodes = new Map(opts.add ? nodes.value : [])
      const nextEdges = new Map(opts.add ? edges.value : [])
      const nextLeft = new Map(opts.add ? left.value : [])
      for (const n of got.nodes) nextNodes.set(n.id, n)
      for (const e of got.edges) {
        // Made anew from either end: one link, whichever of the two was opened first.
        const [a, b] = HINTS.has(e.type) ? [e.from, e.to].sort() : [e.from, e.to]
        nextEdges.set(`${a}\0${e.type}\0${b}`, e)
      }
      nextLeft.set(got.id, got.left)
      edges.value = nextEdges
      left.value = nextLeft
      nodes.value = nextNodes
      focusId.value = got.id
      return true
    } catch (e) {
      if (!gate.isStale(seq)) error.value = e instanceof Error ? e.message : String(e)
      return false
    } finally {
      if (!gate.isStale(seq)) loading.value = false
    }
  }

  /**
   * Opens `id`, and then what it leads to, one after the other: from a company to the maker it names,
   * its product, and the attack on it; from an event to what it strikes, and to those who need that
   * by another name. Along links that carry their proof, that strike, or that join two names. Not
   * through `needs` beyond the first thing, which would bring every other company that needs the same.
   */
  async function follow(id: string, most = 6): Promise<boolean> {
    if (!(await open(id))) return false
    const seen = new Set([id])
    const next = facts(id).map((f) => f.other.id)
    const strikes = (e: KnowledgeEdge) => linkTypes.value[e.type]?.strikes === true
    for (const e of edges.value.values()) if (e.from === id && strikes(e)) next.push(e.to)
    while (next.length && seen.size < most) {
      const at = next.shift() as string
      if (seen.has(at)) continue
      seen.add(at)
      if (!(await open(at, { add: true }))) return false
      for (const e of edges.value.values()) {
        const proven = e.type !== 'needs' && proofOf(e.props).length > 0
        if (!proven && e.type !== 'same_name') continue
        if (e.from === at) next.push(e.to)
        else if (e.to === at) next.push(e.from)
      }
    }
    focusId.value = id
    return true
  }

  /**
   * Of what a rule derived, the first `most` lines, which are the closest: the others are left out,
   * with the entities that only they lead to.
   */
  function closest(got: KnowledgeNeighbourhood, most: number): KnowledgeNeighbourhood {
    const derived = got.edges.filter((e) => e.derived)
    if (derived.length <= most) return got
    const dropped = new Set(derived.slice(most))
    const kept = got.edges.filter((e) => !dropped.has(e))
    const reached = new Set([got.id, ...kept.flatMap((e) => [e.from, e.to])])
    return { ...got, edges: kept, nodes: got.nodes.filter((n) => reached.has(n.id)) }
  }

  function close(): void {
    gate.bump()
    loading.value = false
    error.value = null
    edges.value = new Map()
    left.value = new Map()
    nodes.value = new Map()
    focusId.value = null
  }

  /** What is open, in the shape the graph draws. */
  const artifact = computed<ParsedArtifact | null>(() => {
    if (nodes.value.size === 0) return null
    const drawnNodes = [...nodes.value.values()].map((n) => ({
      id: n.id,
      type: n.entity_type,
      // The panel section reads the rest from here, so the generic text and rows do not repeat it.
      properties: { name: n.label, label: n.label },
    }))
    const drawnEdges = [...edges.value.values()].map((e) => ({
      type: e.type,
      from: e.from,
      to: e.to,
      properties: e.props,
    }))
    const nodeTypes: Record<string, number> = {}
    for (const n of drawnNodes) nodeTypes[n.type] = (nodeTypes[n.type] ?? 0) + 1
    return {
      name: 'reference',
      kind: 'kg',
      episodeId: null,
      nodes: drawnNodes.length,
      edges: drawnEdges.length,
      nodeTypes,
      data: { nodes: drawnNodes, edges: drawnEdges },
    }
  })

  /** The graph to draw given the corpus's: that one while nothing is open here. */
  function drawn(corpus: ParsedArtifact | null): ParsedArtifact | null {
    const mine = artifact.value
    if (!mine) return corpus
    return corpus && withCorpus.value ? unionParsedArtifacts(corpus, mine) : mine
  }

  return {
    datasets,
    kinds,
    linkTypes,
    nodes,
    edges,
    left,
    focusId,
    withCorpus,
    loading,
    error,
    available,
    isOpen,
    artifact,
    hydrate,
    kindLabel,
    kindPlural,
    linkLabel,
    propertiesOf,
    looksVersion,
    facts,
    has,
    open,
    follow,
    close,
    drawn,
  }
})
