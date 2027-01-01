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
import { BY_ID, iconCreditOf, iconOf, learnKinds, LOOKS } from '../knowledge/kinds'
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

  /** The looks as modules declare them and the server gives them: nothing of them is in the viewer. */
  const LINES = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" stroke="currentColor"><path d="M1 1h2"/></svg>'
  const HOLES = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 85 85"><path d="M1 1h2"/></svg>'
  const lines = { form: 'lines', media: 'image/svg+xml', sha: 'lines', svg: LINES }
  const whole = (sha: string) => ({ form: 'whole', media: 'image/png', sha, credit: `By the makers of ${sha}` })
  const disc = (at: string) => ({ form: 'on_disc', media: 'image/svg+xml', sha: `disc-${at}`, disc: at, svg: HOLES })
  const kind = (name: string, look?: object, event = false) => ({
    name,
    label: name.split('.').pop()!,
    plural: name,
    definition: '',
    is_not: '',
    event,
    look: look ?? null,
  })
  const drawn = (colour: string, shape: string, size: number, icon?: object) => ({ colour, border: '#111111', shape, size, icon })
  const DECLARED = {
    entity_types: [
      kind('product', drawn('#2f7d8c', 'round-hexagon', 34, lines)),
      kind('company', drawn('#5b6f2a', 'round-rectangle', 36, lines)),
      kind('country', drawn('#3f6fa8', 'ellipse', 32, lines)),
      kind('event.rule', drawn('#73539c', 'round-octagon', 44, lines), true),
      kind('security.group', drawn('#8c2f5b', 'ellipse', 38, whole('intrusion-set'))),
      kind('security.technique', drawn('#a8601f', 'ellipse', 26, whole('attack-pattern'))),
      kind('security.detection', drawn('#4a6aa5', 'ellipse', 24, disc('42.5'))),
      // A module that declares no look for its types: they are told apart all the same.
      kind('shop.gadget'),
      kind('shop.sale', undefined, true),
    ],
    relationship_types: [],
    looks_by_id: [
      { id_prefix: 'object:stix:x-mitre-tactic--', icon: whole('tactic'), shape: 'round-rectangle' },
      { id_prefix: 'object:stix:intrusion-set--', icon: whole('intrusion-set') },
      { id_prefix: 'object:stix:threat-actor--', icon: whole('threat-actor') },
      { id_prefix: 'object:stix:', icon: disc('90') },
      // A beginning that would break out of the graph's selector is not taken.
      { id_prefix: 'object:"x', icon: whole('odd') },
    ],
  }
  const rules = () => graphStylesheet.list().flatMap((s) => s.rules({ compact: false }))

  it('tells the graph when the looks arrive, so that what is drawn already is drawn again', async () => {
    api.fetchKnowledgeTypes.mockResolvedValue(DECLARED)
    const version = () => graphStylesheet.list().find((s) => s.id === 'knowledge')!.version!()
    const before = version()
    await useKnowledgeStore().hydrate()
    expect(version()).toBe(before + 1)
    await useKnowledgeStore().hydrate()
    expect(version()).toBe(before + 2)
  })

  it('draws every kind as its module declares it, and gives a spare colour to one that declares none', async () => {
    api.fetchKnowledgeTypes.mockResolvedValue(DECLARED)
    await useKnowledgeStore().hydrate()
    expect(graphTypeTraits.list().some((t) => t.id === 'knowledge')).toBe(true)
    expect(Object.keys(LOOKS).sort()).toEqual(DECLARED.entity_types.map((k) => k.name).sort())
    for (const k of Object.keys(LOOKS)) {
      expect(graphNodeFill(k), k).not.toBe(GRAPH_NODE_UNKNOWN_FILL)
      expect(graphTypeIcon(k) ?? graphTypeAvatarLetter(k), k).toBeTruthy()
    }
    expect(LOOKS['security.group']).toMatchObject({ background: '#8c2f5b', border: '#111111', shape: 'ellipse', size: 38 })
    // No look declared: a colour of its own, its letter, and an octagon when it is an event.
    expect(LOOKS['shop.gadget']!.icon).toBeUndefined()
    expect(LOOKS['shop.gadget']!.background).not.toBe(LOOKS['shop.sale']!.background)
    expect([LOOKS['shop.gadget']!.shape, LOOKS['shop.sale']!.shape]).toEqual(['round-rectangle', 'round-octagon'])
    expect(graphTypeAvatarLetter('shop.gadget')).toBe('G')
    expect(graphTypeIcon('Topic')).toBeNull()
    // Another answer of the server replaces what was learned: nothing of the old one stays.
    learnKinds([kind('product', drawn('#000000', 'ellipse', 10))])
    expect(Object.keys(LOOKS)).toEqual(['product'])
    expect(BY_ID).toEqual([])
  })

  it('tells events, goods, companies and places apart by shape, and events by size', async () => {
    api.fetchKnowledgeTypes.mockResolvedValue(DECLARED)
    await useKnowledgeStore().hydrate()
    const style = (k: string) =>
      rules().find((r) => r.selector === `node[type = "${k}"]`)?.style as Record<string, unknown>
    const kinds = ['event.rule', 'product', 'company', 'country']
    expect(new Set(kinds.map((k) => style(k).shape)).size).toBe(kinds.length)
    for (const other of ['product', 'company', 'country', 'security.technique']) {
      expect(style('event.rule').width, other).toBeGreaterThan(style(other).width as number)
    }
    for (const [k, look] of Object.entries(LOOKS)) {
      if (look.icon) expect(style(k)['background-image'], k).toBe(look.glyph ?? look.icon)
    }
    // Lines are drawn in white, alone for the graph and on a tile of the kind's colour for lists.
    const glyph = decodeURIComponent(LOOKS.product!.glyph!)
    expect(glyph).toMatch(/<svg [^>]*stroke="#ffffff"[^>]*>\s*<path/)
    expect(glyph).not.toContain('currentColor')
    expect(decodeURIComponent(LOOKS.product!.icon!)).toContain('fill="#2f7d8c"')
    // An icon that is complete in itself is asked for from the platform, by its content.
    expect(LOOKS['security.group']!.icon).toBe('/api/knowledge/icons/intrusion-set')
    expect(LOOKS['security.group']!.glyph).toBeUndefined()
    // A drawing with holes is laid on a white disc, around the middle its module names.
    expect(decodeURIComponent(LOOKS['security.detection']!.icon!)).toContain('<circle cx="42.5" cy="42.5"')
  })

  it('gives an entity the icon of what its id begins with, when a module says so', async () => {
    api.fetchKnowledgeTypes.mockResolvedValue(DECLARED)
    await useKnowledgeStore().hydrate()
    const id = (type: string) => `object:stix:${type}--1`
    // Two of a source's types in one kind: the kind alone would give them one icon.
    expect(iconOf(id('threat-actor'), 'security.group')).toBe('/api/knowledge/icons/threat-actor')
    expect(iconOf(id('intrusion-set'), 'security.group')).toBe('/api/knowledge/icons/intrusion-set')
    // What no beginning fits has the icon of its kind.
    expect(iconOf('object:misp:x', 'security.group')).toBe('/api/knowledge/icons/intrusion-set')
    expect(iconOf('object:misp:x', 'shop.gadget')).toBeNull()
    // The longest beginning that fits is the one: any other STIX type has the general icon.
    const general = iconOf(id('x-somebody-thing'), 'security.technique')
    expect(decodeURIComponent(general!)).toContain('<circle cx="90" cy="90"')
    expect(graphTypeIcon('security.group', id('threat-actor'))).toBe('/api/knowledge/icons/threat-actor')
    expect(BY_ID.map((b) => b.prefix)).not.toContain('object:"x')
    // Whose picture it is goes with the icon that is shown: of the id's beginning, else of the kind.
    expect(iconCreditOf(id('threat-actor'), 'security.group')).toBe('By the makers of threat-actor')
    expect(iconCreditOf('object:misp:x', 'security.group')).toBe('By the makers of intrusion-set')
    expect(iconCreditOf('object:misp:x', 'product')).toBeNull()
    // The canvas: the last rule that fits a node wins, and it is the same icon.
    const onCanvas = (type: string) =>
      rules()
        .filter((r) => id(type).startsWith(/id \^= "([^"]+)"/.exec(r.selector)?.[1] ?? '\0'))
        .map((r) => r.style as Record<string, unknown>)
        .at(-1)
    for (const type of ['threat-actor', 'intrusion-set', 'x-mitre-tactic', 'x-else']) {
      expect(onCanvas(type)!['background-image'], type).toBe(iconOf(id(type)))
    }
    expect(onCanvas('x-mitre-tactic')!.shape).toBe('round-rectangle')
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
