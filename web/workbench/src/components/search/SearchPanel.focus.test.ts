// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('../../api/userPreferencesApi', () => ({
  fetchUserPreferences: vi.fn().mockResolvedValue(null),
  patchUserPreferences: vi.fn().mockResolvedValue(null),
  replaceUserPreferences: vi.fn().mockResolvedValue(null),
}))

import type { SearchHit } from '../../api/searchApi'
import { useArtifactsStore } from '../../stores/artifacts'
import { useSearchStore } from '../../stores/search'
import { useSubjectStore } from '../../stores/subject'
import SearchPanel from './SearchPanel.vue'

const STUBS = {
  ResultCard: {
    name: 'ResultCard',
    props: ['hit', 'libraryOpensEnabled'],
    emits: ['focus', 'open-library'],
    template: '<div data-stub="result-card" />',
  },
  ResultSetOperatorBar: true,
  TranscriptViewerDialog: true,
}

function hit(docType: string, sourceId: string, text: string): SearchHit {
  return { score: 0.5, text, metadata: { doc_type: docType, source_id: sourceId } } as SearchHit
}

async function focusFrom(row: SearchHit) {
  useSearchStore().results = [row]
  vi.spyOn(useArtifactsStore(), 'appendRelativeArtifacts').mockResolvedValue(undefined as never)
  const w = mount(SearchPanel, { global: { stubs: STUBS } })
  await flushPromises()
  w.findComponent({ name: 'ResultCard' }).vm.$emit('focus', row)
  await flushPromises()
  return w
}

describe('SearchPanel — Open on graph', () => {
  beforeEach(() => setActivePinia(createPinia()))

  it('opens a kg_topic hit titled by its text, the label the row showed', async () => {
    await focusFrom(hit('kg_topic', 'topic:integration-technology', 'technology integration'))
    const subject = useSubjectStore()
    expect(subject.graphNodeCyId).toBe('topic:integration-technology')
    expect(subject.graphNodeUiLabel).toBe('technology integration')
  })

  it('opens an insight hit with no label: its text is a passage, not a name', async () => {
    await focusFrom(hit('insight', 'insight:1', 'A long passage about markets.'))
    const subject = useSubjectStore()
    expect(subject.graphNodeCyId).toBe('insight:1')
    expect(subject.graphNodeUiLabel).toBeNull()
  })
})
