import { afterEach, describe, expect, it, vi } from 'vitest'

import { fetchKnowledgeThing, neighbourhoodOf, type ReferenceSlice } from './knowledgeApi'

const source = {
  origin: 'curator',
  dataset: 'Catalogue',
  url: null,
  version: 'v1',
  released_at: null,
  licence: null,
  licence_url: null,
  credit: null,
}

const slice: ReferenceSlice = {
  seed: 'object:test:a',
  unknown_seeds: [],
  nodes: [
    {
      id: 'object:test:a',
      type: 'Object',
      entity_type: 'security.group',
      label: 'A',
      retired: false,
      properties: { first_seen: '2020' },
      sources: [source],
      same: [{ id: 'object:other:a', label: 'a', entity_type: 'security.group', props: {}, datasets: ['Other'], why: [] }],
    },
    { id: 'object:test:b', type: 'Object', entity_type: 'security.malware', label: 'B', retired: true, properties: {}, sources: [source] },
  ],
  edges: [
    {
      type: 'security.uses',
      class: 'descriptive',
      from: 'object:test:a',
      to: 'object:test:b',
      weight: 1,
      properties: { proof: 'said' },
      sources: [source],
    },
  ],
  truncated: {
    reasons: ['per_group'],
    groups_left: [{ type: 'security.uses', way: 'out', entity_type: 'security.malware', count: 4 }],
  },
}

describe('a catalogued entity is read from the graph engine', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('reads a slice of the reference layer as the entity with its neighbours', () => {
    expect(neighbourhoodOf(slice, 'object:other:a')).toEqual({
      id: 'object:test:a',
      asked: 'object:other:a',
      nodes: [
        {
          id: 'object:test:a',
          entity_type: 'security.group',
          label: 'A',
          retired: false,
          props: { first_seen: '2020' },
          sources: [source],
          same: slice.nodes[0].same,
        },
        { id: 'object:test:b', entity_type: 'security.malware', label: 'B', retired: true, props: {}, sources: [source] },
      ],
      edges: [
        { type: 'security.uses', from: 'object:test:a', to: 'object:test:b', props: { proof: 'said' }, sources: [source] },
      ],
      left: [{ type: 'security.uses', way: 'out', entity_type: 'security.malware', count: 4 }],
    })
  })

  it('says so when no dataset that may be shown states the entity', () => {
    const none = { ...slice, seed: null, unknown_seeds: ['object:test:x'], nodes: [], edges: [] }
    expect(() => neighbourhoodOf(none, 'object:test:x')).toThrow('no dataset that may be shown states this')
  })

  it('asks the graph API, with the id as the node', async () => {
    const fetched = vi.fn(async () => new Response(JSON.stringify(slice), { status: 200 }))
    vi.stubGlobal('fetch', fetched)
    const got = await fetchKnowledgeThing('object:test:a & b')
    expect(got.id).toBe('object:test:a')
    const asked = String((fetched.mock.calls[0] as unknown[])[0])
    expect(asked).toContain('/api/graph/presets/slice.reference?node=object%3Atest%3Aa+%26+b')
    await fetchKnowledgeThing('object:test:a', { derived: true })
    expect(String((fetched.mock.calls[1] as unknown[])[0])).toContain('node=object%3Atest%3Aa&with=derived')
  })

  it('marks what a rule derived, and nothing else', () => {
    const derived = {
      type: 'potentially_affects',
      class: 'derived',
      from: 'object:test:a',
      to: 'object:test:b',
      weight: 1,
      properties: { rule: 'exposure', level: 'dependent', path: ['B needs A'] },
      sources: [],
    }
    const got = neighbourhoodOf({ ...slice, edges: [...slice.edges, derived] }, 'object:test:a')
    expect(got.edges.map((e) => e.derived)).toEqual([undefined, true])
    expect(got.edges[1].props).toEqual({ rule: 'exposure', level: 'dependent', path: ['B needs A'] })
  })
})
