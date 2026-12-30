import { afterEach, describe, expect, it } from 'vitest'

import { graphNodeLegendLabel } from './colors'
import { contentTypeInfo, itemNoun, parseContentTypeInfo } from './contentTypes'
import type { ParsedArtifact } from '../types/artifact'
import { metadataPathFromEpisodeProperties } from './graphEpisodeMetadata'
import { selectRelPathsForGraphLoad } from './graphEpisodeSelection'
import { applyGraphFilters, defaultFilterState, nodeTypeCounts, parseArtifact } from './parsing'
import { isItemGroup, nodeKindLabel, visualGroupForNode } from './visualGroup'

const memo = { name: 'memo', label: 'Memos', card_kind: 'memo', catalogued: true, searchable: true }

function row(stem: string, day: number, contentType?: string) {
  return {
    relative_path: `${stem}.kg.json`,
    kind: 'kg',
    publish_date: `2026-11-${String(day).padStart(2, '0')}`,
    content_type: contentType,
  }
}

describe('an extension type in the graph (#2849)', () => {
  afterEach(() => {
    contentTypeInfo.value = []
  })

  it('is drawn as its own group and named by its card kind, never as an episode', () => {
    contentTypeInfo.value = parseContentTypeInfo([memo])
    const node = { id: 'n', type: 'ContentItem', properties: { content_type: 'memo' } }
    expect(visualGroupForNode(node)).toBe('Item')
    expect(nodeKindLabel('ContentItem', 'memo')).toBe('Memo')
    expect(nodeKindLabel('ContentItem', 'unknown_type')).toBe('Item')
    expect(nodeKindLabel('ContentItem')).toBe('Episode')
    expect(nodeKindLabel('ContentItem', 'podcast_episode')).toBe('Episode')
  })

  it('gives each type its share of the default load, so a large one cannot push podcasts out', () => {
    const rows = [row('p1', 1), row('p2', 2)]
    for (let day = 3; day <= 12; day += 1) rows.push(row(`m${day}`, day, 'memo'))
    const got = selectRelPathsForGraphLoad(rows, '', 4)
    expect(got.selectedRelPaths).toEqual(['m11.kg.json', 'm12.kg.json', 'p1.kg.json', 'p2.kg.json'])
    expect(got).toMatchObject({ episodeCount: 4, wasCapped: true })
  })

  it('takes the newest of a corpus of one type, as before', () => {
    const rows = [row('p1', 1), row('p2', 2), row('p3', 3)]
    expect(selectRelPathsForGraphLoad(rows, '', 2).selectedRelPaths).toEqual([
      'p2.kg.json',
      'p3.kg.json',
    ])
  })

  it('leaves a type with few items its unused share to the others', () => {
    const rows = [row('p1', 1), row('m2', 2, 'memo'), row('m3', 3, 'memo'), row('m4', 4, 'memo')]
    expect(selectRelPathsForGraphLoad(rows, '', 3).selectedRelPaths).toEqual([
      'm3.kg.json',
      'm4.kg.json',
      'p1.kg.json',
    ])
  })
})

describe('wording and node matching with an extension type', () => {
  afterEach(() => {
    contentTypeInfo.value = []
  })

  it('says items only while the corpus holds another type', () => {
    expect([itemNoun(1), itemNoun(2)]).toEqual(['episode', 'episodes'])
    contentTypeInfo.value = [memo]
    expect([itemNoun(1), itemNoun(2)]).toEqual(['item', 'items'])
  })

  it('names the item group by its types in the legend, else Item', () => {
    contentTypeInfo.value = [memo]
    expect(graphNodeLegendLabel('Item')).toBe('Memos')
    contentTypeInfo.value = [memo, { ...memo, name: 'note', label: 'Notes' }]
    expect(graphNodeLegendLabel('Item')).toBe('Memos, Notes')
    contentTypeInfo.value = [memo, { ...memo, name: 'a', label: 'Annual reports' }, { ...memo, name: 'b', label: 'Speeches' }]
    expect(graphNodeLegendLabel('Item')).toBe('Item')
  })

  it('treats an item node of either group as an item', () => {
    expect(['Episode', 'Item', 'Article', 'Topic'].map(isItemGroup)).toEqual([true, true, false, false])
  })
})

describe('the graph’s Types filter with an extension type', () => {
  afterEach(() => {
    contentTypeInfo.value = []
  })

  const nodes = [
    { id: 'a', type: 'ContentItem', properties: { content_type: 'memo' } },
    { id: 'b', type: 'ContentItem', properties: { content_type: 'podcast_episode' } },
    { id: 'c', type: 'Topic' },
  ]

  it('counts, names and hides each extension type by itself', () => {
    contentTypeInfo.value = [memo]
    expect(nodeTypeCounts(nodes)).toEqual({ 'ContentItem:memo': 1, ContentItem: 1, Topic: 1 })
    expect(graphNodeLegendLabel('ContentItem:memo')).toBe('Memos')
    expect(graphNodeLegendLabel('ContentItem')).toBe('Episode')
    const art = { data: { nodes, edges: [] } } as unknown as ParsedArtifact
    const state = defaultFilterState(art)!
    state.allowedTypes['ContentItem:memo'] = false
    expect(applyGraphFilters(art, state).data.nodes!.map((n) => n.id)).toEqual(['b', 'c'])
  })
})

describe('an extension item node leads to its document', () => {
  it('states the metadata path of the artifact that holds it, as an episode node does', () => {
    const art = parseArtifact(
      '0001.kg.json',
      {
        item_id: 'item:memo:1',
        nodes: [
          { id: 'item:memo:1', type: 'ContentItem', properties: { content_type: 'memo' } },
          { id: 'episode:p', type: 'ContentItem', properties: { content_type: 'podcast_episode' } },
        ],
        edges: [],
      },
      'sources/memo/desk/run_1/metadata/0001.kg.json',
    )
    const [memoNode, podcastNode] = art.data.nodes!
    expect(metadataPathFromEpisodeProperties(memoNode!)).toBe(
      'sources/memo/desk/run_1/metadata/0001.metadata.json',
    )
    expect(metadataPathFromEpisodeProperties(podcastNode!)).toBeNull()
  })
})
