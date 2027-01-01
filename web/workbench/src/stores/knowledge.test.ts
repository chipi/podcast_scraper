// @vitest-environment happy-dom
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { KnowledgeNeighbourhood } from '../api/knowledgeApi'
import type { ParsedArtifact } from '../types/artifact'

const api = vi.hoisted(() => ({
  fetchKnowledgeTypes: vi.fn(),
  fetchKnowledgeDatasets: vi.fn(),
  fetchKnowledgeThing: vi.fn(),
}))
vi.mock('../api/knowledgeApi', () => api)

import { artifactTransforms, graphStylesheet, graphTypeTraits } from '../extensions'
import '../knowledge/register'
import { iconOf, KIND_LOOKS } from '../knowledge/kinds'
import { graphNodeFill, GRAPH_NODE_UNKNOWN_FILL } from '../utils/colors'
import { graphTypeAvatarLetter, graphTypeIcon } from '../utils/graphTypeAvatar'
import { toCytoElements } from '../utils/parsing'
import { useKnowledgeStore } from './knowledge'

function around(id: string, others: string[]): KnowledgeNeighbourhood {
  const node = (n: string) => ({
    id: n,
    entity_type: 'security.technique',
    label: n.toUpperCase(),
    retired: false,
    props: {},
    sources: [],
  })
  return {
    id,
    nodes: [id, ...others].map(node),
    edges: others.map((o) => ({ type: 'security.uses', from: id, to: o, props: {}, sources: [] })),
    left: [],
  }
}

const corpus: ParsedArtifact = {
  name: 'corpus',
  kind: 'kg',
  episodeId: null,
  nodes: 1,
  edges: 0,
  nodeTypes: { Topic: 1 },
  data: { nodes: [{ id: 'topic:x', type: 'Topic', properties: { label: 'X' } }], edges: [] },
}

describe('useKnowledgeStore', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    api.fetchKnowledgeTypes.mockResolvedValue({
      entity_types: [],
      relationship_types: [
        { name: 'security.uses', label: 'uses', inverse_label: 'used by', definition: '', is_not: '' },
      ],
    })
    api.fetchKnowledgeDatasets.mockResolvedValue({ datasets: [{ show: 'yes' }] })
  })

  it('leaves the corpus graph as it is until something is opened, and after it is closed', async () => {
    const store = useKnowledgeStore()
    expect(store.drawn(corpus)).toBe(corpus)
    api.fetchKnowledgeThing.mockResolvedValue(around('a', ['b']))
    await store.open('a')
    expect(store.drawn(corpus)?.data.nodes?.map((n) => n.id)).toEqual(['a', 'b'])
    store.withCorpus = true
    expect(store.drawn(corpus)?.data.nodes?.map((n) => n.id)).toEqual(['topic:x', 'a', 'b'])
    store.close()
    expect(store.drawn(corpus)).toBe(corpus)
  })

  it('adds to what is open on expand, and replaces it on a fresh open', async () => {
    const store = useKnowledgeStore()
    api.fetchKnowledgeThing.mockResolvedValueOnce(around('a', ['b']))
    await store.open('a')
    api.fetchKnowledgeThing.mockResolvedValueOnce(around('b', ['c']))
    await store.open('b', { add: true })
    expect([...store.nodes.keys()]).toEqual(['a', 'b', 'c'])
    api.fetchKnowledgeThing.mockResolvedValueOnce(around('z', []))
    await store.open('z')
    expect([...store.nodes.keys()]).toEqual(['z'])
  })

  it('keeps what is open when the server fails, and says why', async () => {
    const store = useKnowledgeStore()
    api.fetchKnowledgeThing.mockResolvedValueOnce(around('a', []))
    await store.open('a')
    api.fetchKnowledgeThing.mockRejectedValueOnce(new Error('gone'))
    expect(await store.open('b')).toBe(false)
    expect(store.has('a')).toBe(true)
    expect(store.error).toBe('gone')
  })

  it('offers nothing when no dataset may be shown, or the server has no such routes', async () => {
    const store = useKnowledgeStore()
    api.fetchKnowledgeDatasets.mockResolvedValueOnce({ datasets: [{ show: 'to_verify' }] })
    await store.hydrate()
    expect(store.available).toBe(false)
    api.fetchKnowledgeTypes.mockRejectedValueOnce(new Error('404'))
    await store.hydrate()
    expect(store.available).toBe(false)
  })

  it('is drawn through the viewer slots, with every link named', async () => {
    const store = useKnowledgeStore()
    await store.hydrate()
    api.fetchKnowledgeThing.mockResolvedValue(around('a', ['b']))
    await store.open('a')
    const art = artifactTransforms.list().reduce<ParsedArtifact | null>((x, t) => t.transform(x), null)
    const edge = toCytoElements(art!).find((e) => e.data.source)
    const rules = graphStylesheet.list().flatMap((s) => s.rules({ compact: false }))
    const rule = rules.find((r) => r.selector === `edge[edgeType = "${edge!.data.edgeType}"]`)
    expect((rule?.style as Record<string, unknown>).label).toBe('uses')
  })

  it('gives every kind a colour of its own table and an icon or a letter', () => {
    expect(graphTypeTraits.list().some((t) => t.id === 'knowledge')).toBe(true)
    for (const kind of Object.keys(KIND_LOOKS)) {
      expect(graphNodeFill(kind), kind).not.toBe(GRAPH_NODE_UNKNOWN_FILL)
      expect(graphTypeIcon(kind) ?? graphTypeAvatarLetter(kind), kind).toBeTruthy()
    }
    expect(graphTypeAvatarLetter('security.tactic')).toBe('T')
    expect(graphTypeIcon('Topic')).toBeNull()
  })

  it('tells events, goods, companies and places apart by shape, and events by size', () => {
    const rules = graphStylesheet.list().flatMap((s) => s.rules({ compact: false }))
    const style = (kind: string) =>
      rules.find((r) => r.selector === `node[type = "${kind}"]`)?.style as Record<string, unknown>
    const kinds = ['event.rule', 'product', 'company', 'country']
    expect(new Set(kinds.map((k) => style(k).shape)).size).toBe(kinds.length)
    for (const other of ['product', 'company', 'country', 'security.technique']) {
      expect(style('event.rule').width, other).toBeGreaterThan(style(other).width as number)
    }
    for (const [kind, k] of Object.entries(KIND_LOOKS)) {
      expect(k.icon, kind).toMatch(/^data:image|\.png/)
      expect(style(kind)['background-image'], kind).toBe(k.glyph ?? k.icon)
    }
    const svg = decodeURIComponent(KIND_LOOKS.product!.glyph!)
    expect(svg).toMatch(/<svg [^>]*stroke="#ffffff"[^>]*>\s*<path/)
    expect(svg).not.toContain('currentColor')
  })

  it('gives what comes from STIX the icon of its STIX type, and of no other', () => {
    const id = (type: string) => `object:stix:${type}--1`
    // Two types of one kind: the kind alone would give them one icon.
    expect(iconOf(id('threat-actor'), 'security.group')).toMatch(/threat-actor/)
    expect(iconOf(id('intrusion-set'), 'security.group')).toMatch(/intrusion-set/)
    expect(iconOf(id('grouping'), 'security.analysis')).toMatch(/grouping/)
    expect(iconOf('object:misp:x', 'security.group')).toMatch(/intrusion-set/)
    // MITRE's own types have an icon each; what neither knows has the one for custom objects.
    const mitre = ['tactic', 'asset', 'analytic', 'data-source', 'data-component'].map((t) =>
      iconOf(id(`x-mitre-${t}`), 'security.detection'),
    )
    const custom = iconOf(id('x-somebody-thing'), 'security.asset')
    expect(custom).toMatch(/^data:image\/svg/)
    expect(new Set([...mitre, custom]).size).toBe(mitre.length + 1)
    expect(graphTypeIcon('security.group', id('threat-actor'))).toMatch(/threat-actor/)
    // The canvas: the last rule that fits a node wins.
    const drawn = (type: string) =>
      graphStylesheet
        .list()
        .flatMap((s) => s.rules({ compact: false }))
        .filter((r) => id(type).startsWith(/id \^= "([^"]+)"/.exec(r.selector)?.[1] ?? '\0'))
        .map((r) => (r.style as Record<string, unknown>)['background-image'])
        .at(-1)
    for (const type of ['threat-actor', 'grouping', 'file', 'x-mitre-analytic', 'x-else']) {
      expect(drawn(type), type).toBe(iconOf(id(type)))
    }
  })

  it('draws a link of two equal names once, whichever end was opened first', async () => {
    const store = useKnowledgeStore()
    const twin = (from: string, to: string) => ({
      ...around(from, [to]),
      edges: [{ type: 'same_name', from, to, props: {}, sources: [] }],
    })
    api.fetchKnowledgeThing.mockResolvedValueOnce(twin('a', 'b'))
    await store.open('a')
    api.fetchKnowledgeThing.mockResolvedValueOnce(twin('b', 'a'))
    await store.open('b', { add: true })
    expect(store.edges.size).toBe(1)
  })

  it('gives a kind it has no look for its own colour and word', async () => {
    api.fetchKnowledgeTypes.mockResolvedValue({
      entity_types: [
        { name: 'shop.gadget', label: 'Gadget', plural: 'Gadgets', definition: '', is_not: '' },
        { name: 'shop.maker', label: 'Maker', plural: 'Makers', definition: '', is_not: '' },
      ],
      relationship_types: [],
    })
    await useKnowledgeStore().hydrate()
    const [gadget, maker] = ['shop.gadget', 'shop.maker'].map((k) => graphNodeFill(k))
    expect(gadget).not.toBe(GRAPH_NODE_UNKNOWN_FILL)
    expect(maker).not.toBe(gadget)
    expect(graphTypeTraits.list().find((t) => t.id === 'knowledge')?.chrome?.['shop.maker']).toMatchObject({
      legendLabel: 'Maker',
    })
  })

  it('lists the facts of a thing with their words, from either end, and none without words', async () => {
    const got = around('a', ['b', 'c'])
    got.edges[0]!.props = {
      checked: 'Agreed by 3 readers',
      proof: [{ quote: 'We rely on b.', document: 'Report', date: '2021-02-05', url: 'https://x.test' }, { quote: '' }, 7],
    }
    api.fetchKnowledgeThing.mockResolvedValue(got)
    const store = useKnowledgeStore()
    await store.hydrate()
    await store.open('a')
    expect(store.facts('a')).toMatchObject([
      { link: 'uses', other: { id: 'b' }, checked: 'Agreed by 3 readers', proof: [{ quote: 'We rely on b.' }] },
    ])
    expect(store.facts('b')).toMatchObject([{ link: 'used by', other: { id: 'a' } }])
    expect(store.facts('c')).toEqual([])
  })

  it('draws only the closest of what a rule derived, and leaves out the entities only the others reach', async () => {
    const store = useKnowledgeStore()
    const node = (id: string) => ({ id, entity_type: 'product', label: id, retired: false, props: {}, sources: [] })
    const line = (to: string) => ({
      type: 'potentially_affects',
      from: 'a',
      to,
      props: {},
      sources: [],
      derived: true as const,
    })
    api.fetchKnowledgeThing.mockResolvedValueOnce({
      id: 'a',
      nodes: [node('a'), node('b'), node('c'), node('d')],
      edges: [{ type: 'security.uses', from: 'a', to: 'd', props: {}, sources: [] }, line('b'), line('c'), line('d')],
      left: [],
    })
    expect(await store.open('a', { derived: 1 })).toBe(true)
    expect(api.fetchKnowledgeThing).toHaveBeenLastCalledWith('a', { derived: true })
    // The first line is the closest. `d` stays: a dataset states a link to it.
    expect([...store.nodes.keys()]).toEqual(['a', 'b', 'd'])
    expect([...store.edges.values()].map((e) => `${e.type} ${e.to}`)).toEqual(['security.uses d', 'potentially_affects b'])
    // Asked without it, the rule is not asked for.
    api.fetchKnowledgeThing.mockResolvedValueOnce({ id: 'a', nodes: [node('a')], edges: [], left: [] })
    await store.open('a')
    expect(api.fetchKnowledgeThing).toHaveBeenLastCalledWith('a', { derived: false })
  })
})
