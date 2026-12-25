import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'

import type { ArtifactData } from '../types/artifact'
import {
  applyGraphFilters,
  defaultFilterState,
  findEpisodeGraphNodeIdForEpisodeKey,
  parseArtifact,
  toCytoElements,
} from './parsing'
import { visualGroupForNode } from './visualGroup'

/** One podcast item as a KG 3.0 file holds it (docs/architecture/kg/kg.v3.schema.json). */
function kg3(): ArtifactData {
  return {
    schema_version: '3.0',
    item_id: 'ep-1',
    content_type: 'podcast_episode',
    extraction: {
      model_version: 'provider:test',
      extracted_at: '2026-01-01T00:00:00Z',
      document_ref: 'transcripts/ep-1.txt',
      variant: 'raw',
    },
    nodes: [
      { id: 'podcast:p1', type: 'Source', properties: { title: 'Show', source_kind: 'podcast' } },
      {
        id: 'episode:ep-1',
        type: 'ContentItem',
        properties: {
          title: 'One',
          content_type: 'podcast_episode',
          source_id: 'podcast:p1',
          feed_id: 'p1',
          published_at: '2025-07-03T00:00:00Z',
        },
      },
      { id: 'person:ana', type: 'Person', properties: { name: 'Ana', role: 'host' } },
    ],
    edges: [
      { type: 'HAS_ITEM', from: 'podcast:p1', to: 'episode:ep-1' },
      { type: 'CONTRIBUTES_TO', from: 'person:ana', to: 'podcast:p1', properties: { role: 'host' } },
    ],
  } as unknown as ArtifactData
}

describe('a KG 3.0 file is read by its own names', () => {
  it('parseArtifact keeps every 3.0 name and invents no 2.x one', () => {
    const data = kg3()
    const art = parseArtifact('ep-1.kg.json', data)
    expect(art.kind).toBe('kg')
    expect(art.episodeId).toBe('ep-1')
    expect(art.nodeTypes).toEqual({ Source: 1, ContentItem: 1, Person: 1 })
    expect(art.data.nodes).toEqual(data.nodes)
    expect(art.data.edges).toEqual(data.edges)
    expect(art.data).not.toHaveProperty('episode_id')
  })

  it('draws a ContentItem as an Episode and a Source as a Podcast (the legend groups)', () => {
    const [source, item] = kg3().nodes!
    expect(visualGroupForNode(source)).toBe('Podcast')
    expect(visualGroupForNode(item)).toBe('Episode')
  })

  it('finds the item node by its logical id', () => {
    const art = parseArtifact('ep-1.kg.json', kg3())
    expect(findEpisodeGraphNodeIdForEpisodeKey(art, 'ep-1')).toBe('episode:ep-1')
  })

  it('dates a ContentItem from published_at', () => {
    const art = parseArtifact('ep-1.kg.json', kg3())
    const ep = toCytoElements(art).find((e) => e.data.id === 'episode:ep-1')!
    expect(ep.data.publishDate).toBe(Date.parse('2025-07-03T00:00:00Z'))
  })

  it('filters by the feed_id of a ContentItem and keeps what hangs off it', () => {
    const art = parseArtifact('ep-1.kg.json', kg3())
    const state = defaultFilterState(art)!
    const kept = applyGraphFilters(art, { ...state, graphFeedFilterId: 'p1' })
    expect(kept.data.nodes!.map((n) => n.id)).toContain('episode:ep-1')
    const none = applyGraphFilters(art, { ...state, graphFeedFilterId: 'other' })
    expect(none.data.nodes!.some((n) => n.type === 'ContentItem')).toBe(false)
  })
})

function kgFilesUnder(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name)
    if (statSync(path).isDirectory()) return kgFilesUnder(path)
    return name.endsWith('.kg.json') ? [path] : []
  })
}

describe('the e2e KG fixtures are KG 3.0', () => {
  const files = kgFilesUnder(resolve(__dirname, '..', '..', 'e2e', 'fixtures'))

  it('finds the fixtures', () => {
    expect(files.length).toBeGreaterThan(0)
  })

  it.each(files.map((f) => [f.split('/e2e/fixtures/')[1], f]))('%s', (_name, file) => {
    const raw = JSON.parse(readFileSync(file as string, 'utf8')) as ArtifactData
    expect(raw.schema_version).toBe('3.0')
    expect(raw).not.toHaveProperty('episode_id')
    expect(raw.item_id).toEqual(expect.any(String))
    expect((raw.extraction as Record<string, unknown>).document_ref).toEqual(expect.any(String))
    const types = new Set((raw.nodes ?? []).map((n) => n.type))
    for (const old of ['Episode', 'Podcast', 'Entity']) expect(types.has(old)).toBe(false)
    expect((raw.nodes ?? []).filter((n) => n.type === 'ContentItem')).toHaveLength(1)
    const edgeTypes = new Set((raw.edges ?? []).map((e) => e.type))
    for (const old of ['HAS_EPISODE', 'HOSTS', 'GUESTS_ON']) expect(edgeTypes.has(old)).toBe(false)
    const item = (raw.nodes ?? []).find((n) => n.type === 'ContentItem')!
    expect(item.properties).toHaveProperty('published_at')
    expect(item.properties).not.toHaveProperty('publish_date')
    expect(item.properties).not.toHaveProperty('podcast_id')
    expect(parseArtifact('x.kg.json', raw).episodeId).toBe(raw.item_id)
  })
})
