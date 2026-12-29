import { afterEach, describe, expect, it } from 'vitest'

import { contentTypeInfo, parseContentTypeInfo } from './contentTypes'
import { selectRelPathsForGraphLoad } from './graphEpisodeSelection'
import { nodeKindLabel, visualGroupForNode } from './visualGroup'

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
