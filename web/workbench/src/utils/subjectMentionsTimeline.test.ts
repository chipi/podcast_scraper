import { describe, expect, it } from 'vitest'
import type { ParsedArtifact } from '../types/artifact'
import { buildSubjectMentionsTimeline } from './subjectMentionsTimeline'

function art(
  nodes: Array<{ id: string; type: string; properties?: Record<string, unknown> }>,
  edges: Array<{ type: string; from: string; to: string }>,
): ParsedArtifact {
  return {
    name: 'test',
    kind: 'both',
    episodeId: 'merged',
    nodes: nodes.length,
    edges: edges.length,
    nodeTypes: {},
    data: { nodes, edges },
  }
}

describe('buildSubjectMentionsTimeline', () => {
  it('returns empty timeline for null inputs', () => {
    expect(buildSubjectMentionsTimeline(null, 'topic:x')).toEqual({
      months: [],
      total: 0,
      undated: 0,
      episodeCount: 0,
      insightIds: [],
      quoteIds: [],
    })
  })

  it('returns empty timeline when subject node missing', () => {
    const a = art(
      [{ id: 'topic:x', type: 'Topic' }],
      [],
    )
    expect(buildSubjectMentionsTimeline(a, 'topic:nope')).toEqual({
      months: [],
      total: 0,
      undated: 0,
      episodeCount: 0,
      insightIds: [],
      quoteIds: [],
    })
  })

  it('buckets ABOUT-linked insights by linked ContentItem published_at', () => {
    const a = art(
      [
        { id: 'topic:x', type: 'Topic' },
        {
          id: 'i:1',
          type: 'Insight',
          properties: { episode_id: 'ep-a' },
        },
        {
          id: 'i:2',
          type: 'Insight',
          properties: { episode_id: 'ep-b' },
        },
        {
          id: 'i:3',
          type: 'Insight',
          properties: { episode_id: 'ep-a' },
        },
        {
          id: 'episode:ep-a',
          type: 'ContentItem',
          properties: { published_at: '2024-03-15T12:00:00Z' },
        },
        {
          id: 'episode:ep-b',
          type: 'ContentItem',
          properties: { published_at: '2024-05-02T08:00:00Z' },
        },
      ],
      [
        { type: 'ABOUT', from: 'i:1', to: 'topic:x' },
        { type: 'ABOUT', from: 'i:2', to: 'topic:x' },
        { type: 'ABOUT', from: 'i:3', to: 'topic:x' },
      ],
    )
    const t = buildSubjectMentionsTimeline(a, 'topic:x')
    expect(t.months).toEqual([
      { ymd: '2024-03', count: 2 },
      { ymd: '2024-05', count: 1 },
    ])
    expect(t.total).toBe(3)
    expect(t.episodeCount).toBe(2)
    expect(t.insightIds.sort()).toEqual(['i:1', 'i:2', 'i:3'])
    expect(t.quoteIds).toEqual([])
  })

  it('counts SPOKEN_BY quotes for a Person subject', () => {
    const a = art(
      [
        { id: 'person:ada', type: 'Person', properties: { name: 'Ada' } },
        { id: 'q:1', type: 'Quote', properties: { episode_id: 'ep-a' } },
        { id: 'q:2', type: 'Quote', properties: { episode_id: 'ep-a' } },
        {
          id: 'episode:ep-a',
          type: 'ContentItem',
          properties: { published_at: '2024-07-04T00:00:00Z' },
        },
      ],
      [
        { type: 'SPOKEN_BY', from: 'q:1', to: 'person:ada' },
        { type: 'SPOKEN_BY', from: 'q:2', to: 'person:ada' },
      ],
    )
    const t = buildSubjectMentionsTimeline(a, 'person:ada')
    expect(t.months).toEqual([{ ymd: '2024-07', count: 2 }])
    expect(t.quoteIds.sort()).toEqual(['q:1', 'q:2'])
    expect(t.insightIds).toEqual([])
  })

  it('counts MENTIONS edges for an Entity subject', () => {
    const a = art(
      [
        { id: 'entity:acme', type: 'Entity', properties: { name: 'ACME', kind: 'org' } },
        { id: 'i:1', type: 'Insight', properties: { episode_id: 'ep-a' } },
        {
          id: 'episode:ep-a',
          type: 'ContentItem',
          properties: { published_at: '2024-01-15' },
        },
      ],
      [{ type: 'MENTIONS', from: 'i:1', to: 'entity:acme' }],
    )
    const t = buildSubjectMentionsTimeline(a, 'entity:acme')
    expect(t.months).toEqual([{ ymd: '2024-01', count: 1 }])
  })

  it('counts items whose linked ContentItem lacks a published_at as undated', () => {
    const a = art(
      [
        { id: 'topic:x', type: 'Topic' },
        { id: 'i:1', type: 'Insight', properties: { episode_id: 'ep-a' } },
        { id: 'i:2', type: 'Insight', properties: { episode_id: 'ep-missing' } },
        {
          id: 'episode:ep-a',
          type: 'ContentItem',
          properties: { published_at: '2024-03-15' },
        },
      ],
      [
        { type: 'ABOUT', from: 'i:1', to: 'topic:x' },
        { type: 'ABOUT', from: 'i:2', to: 'topic:x' },
      ],
    )
    const t = buildSubjectMentionsTimeline(a, 'topic:x')
    expect(t.total).toBe(1)
    expect(t.undated).toBe(1)
    expect(t.months).toEqual([{ ymd: '2024-03', count: 1 }])
    expect(t.insightIds.sort()).toEqual(['i:1', 'i:2'])
  })

  it('falls back to prefix-tolerant lookup when caller passes the bare GI id', () => {
    /** Search hits / explore rollups carry ``speaker_id`` in the bare GI
     * form; after KG merge the actual graph node id is prefixed (`g:`). */
    const a = art(
      [
        { id: 'g:person:ada', type: 'Person', properties: { name: 'Ada' } },
        { id: 'q:1', type: 'Quote', properties: { episode_id: 'ep-a' } },
        {
          id: 'episode:ep-a',
          type: 'ContentItem',
          properties: { published_at: '2024-07-04' },
        },
      ],
      [{ type: 'SPOKEN_BY', from: 'q:1', to: 'g:person:ada' }],
    )
    // Caller passes the BARE form; helper must still find + key off the prefixed id.
    const t = buildSubjectMentionsTimeline(a, 'person:ada')
    expect(t.total).toBe(1)
    expect(t.quoteIds).toEqual(['q:1'])
  })

  it('handles either edge direction (subject as from or to)', () => {
    const a = art(
      [
        { id: 'topic:x', type: 'Topic' },
        { id: 'i:1', type: 'Insight', properties: { episode_id: 'ep-a' } },
        { id: 'i:2', type: 'Insight', properties: { episode_id: 'ep-a' } },
        {
          id: 'episode:ep-a',
          type: 'ContentItem',
          properties: { published_at: '2024-03-15' },
        },
      ],
      [
        { type: 'ABOUT', from: 'i:1', to: 'topic:x' },
        { type: 'RELATED_TO', from: 'topic:x', to: 'i:2' },
      ],
    )
    const t = buildSubjectMentionsTimeline(a, 'topic:x')
    expect(t.total).toBe(2)
    expect(t.insightIds.sort()).toEqual(['i:1', 'i:2'])
  })

  it('counts MENTIONS_PERSON typed edges for a Person subject (RFC-097 v3.0)', () => {
    const a = art(
      [
        { id: 'person:ada', type: 'Person', properties: { name: 'Ada' } },
        { id: 'i:1', type: 'Insight', properties: { episode_id: 'ep-a' } },
        {
          id: 'episode:ep-a',
          type: 'ContentItem',
          properties: { published_at: '2024-02-15' },
        },
      ],
      [{ type: 'MENTIONS_PERSON', from: 'i:1', to: 'person:ada' }],
    )
    const t = buildSubjectMentionsTimeline(a, 'person:ada')
    expect(t.months).toEqual([{ ymd: '2024-02', count: 1 }])
    expect(t.total).toBe(1)
  })

  it('counts MENTIONS_ORG typed edges for an Organization subject (RFC-097 v3.0)', () => {
    const a = art(
      [
        { id: 'org:acme', type: 'Organization', properties: { name: 'Acme' } },
        { id: 'i:1', type: 'Insight', properties: { episode_id: 'ep-a' } },
        {
          id: 'episode:ep-a',
          type: 'ContentItem',
          properties: { published_at: '2024-03-15' },
        },
      ],
      [{ type: 'MENTIONS_ORG', from: 'i:1', to: 'org:acme' }],
    )
    const t = buildSubjectMentionsTimeline(a, 'org:acme')
    expect(t.months).toEqual([{ ymd: '2024-03', count: 1 }])
    expect(t.total).toBe(1)
  })

  it('counts the full MENTIONS family across typed + legacy edges on the same subject', () => {
    // Mid-migration corpus: same Person has one typed + one legacy MENTIONS
    // edge. Timeline must count both (not dedupe by type or skip legacy).
    const a = art(
      [
        { id: 'person:ada', type: 'Person', properties: { name: 'Ada' } },
        { id: 'i:1', type: 'Insight', properties: { episode_id: 'ep-a' } },
        { id: 'i:2', type: 'Insight', properties: { episode_id: 'ep-a' } },
        {
          id: 'episode:ep-a',
          type: 'ContentItem',
          properties: { published_at: '2024-04-15' },
        },
      ],
      [
        { type: 'MENTIONS_PERSON', from: 'i:1', to: 'person:ada' },
        { type: 'MENTIONS', from: 'i:2', to: 'person:ada' },
      ],
    )
    const t = buildSubjectMentionsTimeline(a, 'person:ada')
    expect(t.total).toBe(2)
    expect(t.insightIds.sort()).toEqual(['i:1', 'i:2'])
  })
})
