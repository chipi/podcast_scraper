// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { fetchCorpusEpisodes } from '../../api/corpusLibraryApi'
import { useShellStore } from '../../stores/shell'
import LibraryTypeList from './LibraryTypeList.vue'

vi.mock('../../api/corpusLibraryApi', () => ({ fetchCorpusEpisodes: vi.fn() }))

const row = (name: string, source: string | null) => ({
  metadata_relative_path: `${name}.metadata.json`,
  feed_id: 'f',
  feed_display_title: source,
  episode_title: 'Policy decision',
  publish_date: '2026-12-17',
  has_kg: true,
})

describe('LibraryTypeList', () => {
  beforeEach(() => setActivePinia(createPinia()))

  it('says whose item each row is, and leaves out a source it does not know', async () => {
    const shell = useShellStore()
    shell.corpusPath = '/corpus'
    shell.healthStatus = 'ok'
    vi.mocked(fetchCorpusEpisodes).mockResolvedValue({
      items: [row('a', 'First Bank'), row('b', null)],
      next_cursor: null,
      total: 2,
    } as never)
    const w = mount(LibraryTypeList, { props: { contentType: 'memo' } })
    await flushPromises()
    const rows = w.findAll('[data-testid="library-type-row"]').map((r) => r.text())
    expect(rows[0]).toMatch(/2026-12-17\s*· First Bank/)
    expect(rows[1]).not.toContain('·')
  })
})
