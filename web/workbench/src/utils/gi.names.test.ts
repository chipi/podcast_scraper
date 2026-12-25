import { describe, expect, it } from 'vitest'

import type { ArtifactData, ParsedArtifact } from '../types/artifact'
import { calendarPublishYmdFromParsedArtifact } from './graphEpisodeSelection'
import { collectGraphNodeIdsForEpisodeTerritory } from './episodeGraphTerritory'
import { graphCyIdRepresentsEpisodeNode, findEpisodeGraphNodeIdForMetadataPath } from './graphEpisodeMetadata'
import { graphNodeExpandableForCrossEpisodeExpand } from './graphCrossEpisodeExpand'
import { mergeParsedArtifacts } from './mergeGiKg'
import {
  applyGraphFilters,
  defaultFilterState,
  findEpisodeGraphNodeIdForEpisodeKey,
  parseArtifact,
  personEpisodeAppearances,
  toCytoElements,
} from './parsing'
import { buildSubjectMentionsTimeline } from './subjectMentionsTimeline'
import { visualGroupForNode } from './visualGroup'
import type { Core } from 'cytoscape'

/** A GI artifact as docs/architecture/gi/gi.schema.json names it (and as the server serves it, 3.1). */
function gi(id: string, published = '2026-03-15T00:00:00Z', extra: Record<string, unknown> = {}): ArtifactData {
  return {
    schema_version: '3.1',
    episode_id: id,
    model_version: 'm',
    prompt_version: 'p',
    nodes: [
      {
        id: `episode:${id}`,
        type: 'Episode',
        properties: { podcast_id: 'podcast:p', title: `Title ${id}`, publish_date: published, feed_id: 'f1', ...extra },
      },
      { id: 'person:ana', type: 'Person', properties: { name: 'Ana' } },
      { id: 'topic:t', type: 'Topic', properties: { label: 'T' } },
      { id: `insight:${id}`, type: 'Insight', properties: { text: 'x', episode_id: id, grounded: true } },
    ],
    edges: [
      { type: 'SPOKE_IN', from: 'person:ana', to: `episode:${id}` },
      { type: 'ABOUT', from: `insight:${id}`, to: 'topic:t' },
    ],
  } as unknown as ArtifactData
}

describe('a GI artifact is read by its own names (Episode, episode_id, publish_date)', () => {
  it('parseArtifact takes the episode id from the root episode_id', () => {
    const art = parseArtifact('e1.gi.json', gi('e1'), 'metadata/e1.gi.json')
    expect(art.episodeId).toBe('e1')
    expect(art.sourceCorpusRelPathByEpisodeId).toEqual({ e1: 'metadata/e1.gi.json' })
  })

  it('personEpisodeAppearances lists the episodes with title and date, newest first', () => {
    const a = gi('e1', '2026-01-10T00:00:00Z')
    const b = gi('e2', '2026-03-15T00:00:00Z')
    const art = parseArtifact('m.gi.json', {
      ...a,
      nodes: [...a.nodes!, ...b.nodes!.filter((n) => n.type === 'Episode')],
      edges: [...a.edges!, { type: 'SPOKE_IN', from: 'person:ana', to: 'episode:e2' }],
    })
    expect(personEpisodeAppearances(art, 'person:ana')).toEqual([
      { episodeId: 'episode:e2', title: 'Title e2', publishDate: '2026-03-15' },
      { episodeId: 'episode:e1', title: 'Title e1', publishDate: '2026-01-10' },
    ])
  })

  it('mergeParsedArtifacts aggregates sourceCorpusRelPathByEpisodeId for several GI files', () => {
    const a = { ...parseArtifact('e1.gi.json', gi('e1'), 'metadata/e1.gi.json'), kind: 'gi' as const }
    const b = { ...parseArtifact('e2.gi.json', gi('e2'), 'metadata/e2.gi.json'), kind: 'gi' as const }
    const merged = mergeParsedArtifacts([a, b])!
    expect(merged.sourceCorpusRelPath).toBeNull()
    expect(merged.sourceCorpusRelPathByEpisodeId).toEqual({
      e1: 'metadata/e1.gi.json',
      e2: 'metadata/e2.gi.json',
    })
    expect(merged.data).toHaveProperty('episode_id', 'merged:2-artifacts')
    expect(merged.data).not.toHaveProperty('item_id')
  })

  it('finds the item node by its logical id and draws it as an Episode dated from publish_date', () => {
    const art = parseArtifact('e1.gi.json', gi('e1'))
    expect(findEpisodeGraphNodeIdForEpisodeKey(art, 'e1')).toBe('episode:e1')
    expect(visualGroupForNode(art.data.nodes![0])).toBe('Episode')
    const ep = toCytoElements(art).find((e) => e.data.id === 'episode:e1')!
    expect(ep.data.publishDate).toBe(Date.parse('2026-03-15T00:00:00Z'))
  })

  it('filters by feed_id on an Episode and keeps what hangs off it', () => {
    const art = parseArtifact('e1.gi.json', gi('e1'))
    const state = defaultFilterState(art)!
    const kept = applyGraphFilters(art, { ...state, graphFeedFilterId: 'f1' })
    expect(kept.data.nodes!.map((n) => n.id)).toContain('episode:e1')
    const none = applyGraphFilters(art, { ...state, graphFeedFilterId: 'other' })
    expect(none.data.nodes!.some((n) => n.type === 'Episode')).toBe(false)
  })

  it('dates the artifact from the Episode publish_date', () => {
    const art = parseArtifact('e1.gi.json', gi('e1', '2024-03-15T00:00:00Z'))
    expect(calendarPublishYmdFromParsedArtifact(art, 0)).toBe('2024-03-15')
  })

  it('resolves an Episode by metadata path, opens its rail, and keeps it out of its own territory', () => {
    const want = 'metadata/e1.metadata.json'
    const art = parseArtifact('e1.gi.json', gi('e1', undefined, { metadata_relative_path: want }))
    expect(findEpisodeGraphNodeIdForMetadataPath(art, want)).toBe('episode:e1')
    expect(graphCyIdRepresentsEpisodeNode('x', art.data.nodes![0])).toBe(true)
    const ids = collectGraphNodeIdsForEpisodeTerritory(art, want)
    expect(ids).toContain('insight:e1')
    expect(ids).not.toContain('episode:e1')
  })

  it('does not expand an Episode across episodes', () => {
    const core = {
      $id: () => ({ empty: () => false, isNode: () => true, degree: () => 5 }),
    } as unknown as Core
    expect(
      graphNodeExpandableForCrossEpisodeExpand(core, 'episode:e1', { id: 'episode:e1', type: 'Episode' }),
    ).toBe(false)
  })

  it('buckets a subject\'s insights by the linked Episode publish_date', () => {
    const base = gi('e1', '2024-03-15T00:00:00Z')
    const art: ParsedArtifact = {
      ...parseArtifact('e1.gi.json', base),
      kind: 'both',
    }
    const tl = buildSubjectMentionsTimeline(art, 'topic:t')
    expect(tl.total).toBe(1)
    expect(tl.undated).toBe(0)
    expect(tl.months.map((m) => m.ymd)).toEqual(['2024-03'])
  })
})
