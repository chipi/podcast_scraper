// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import SearchTypeChip from './SearchTypeChip.vue'
import { useSearchStore } from '../../../stores/search'
import { useShellStore } from '../../../stores/shell'
import { contentTypeInfo } from '../../../utils/contentTypes'

describe('SearchTypeChip (UXS-019)', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
  })

  it('is absent when the corpus holds no news', () => {
    const w = mount(SearchTypeChip)
    expect(w.find('[data-testid="search-chip-type"]').exists()).toBe(false)
  })

  it('labels the default and the chosen type, and re-runs the query', async () => {
    const shell = useShellStore()
    shell.contentTypes = ['podcast_episode', 'news_article']
    shell.corpusPath = '/c'
    const search = useSearchStore()
    search.query = 'risk'
    const run = vi.spyOn(search, 'runSearch').mockResolvedValue()
    const w = mount(SearchTypeChip)
    expect(w.get('[data-testid="search-chip-type"]').text()).toBe('Type ▾')
    await w.get('[data-testid="search-type-option-news"]').trigger('click')
    await flushPromises()
    expect(search.filters.contentTypes).toEqual(['news_article'])
    expect(w.get('[data-testid="search-chip-type"]').text()).toBe('Type: News ▾')
    expect(run).toHaveBeenCalledWith('/c')
    await w.get('[data-testid="search-type-option-both"]').trigger('click')
    expect(search.filters.contentTypes).toEqual(['podcast_episode', 'news_article'])
    expect(w.get('[data-testid="search-chip-type"]').text()).toBe('Type: Podcasts and news ▾')
  })

  it('sends content_types only when news is asked', () => {
    // The chip shows only on a corpus that holds news; on one without, no news filter is sent.
    useShellStore().contentTypes = ['podcast_episode', 'news_article']
    const search = useSearchStore()
    expect(search.requestOptions('/c').contentTypes).toBeUndefined()
    search.filters.contentTypes = ['news_article']
    expect(search.requestOptions('/c').contentTypes).toEqual(['news_article'])
  })
})

describe('SearchTypeChip with an extension type (#2850)', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    contentTypeInfo.value = []
  })

  const memo = { name: 'memo', label: 'Memos', card_kind: 'memo', catalogued: true, searchable: true }

  it('offers each searchable type the corpus holds, and everything', async () => {
    contentTypeInfo.value = [memo, { ...memo, name: 'note', label: 'Notes', searchable: false }]
    const search = useSearchStore()
    const w = mount(SearchTypeChip)
    expect(w.findAll('[role="menuitemradio"]').map((b) => b.text().replace('•', '').trim())).toEqual(
      ['Podcasts', 'Memos', 'Everything'],
    )
    await w.get('[data-testid="search-type-option-memo"]').trigger('click')
    expect(search.filters.contentTypes).toEqual(['memo'])
    expect(search.requestOptions('/c').contentTypes).toEqual(['memo'])
  })

  it('goes back to podcasts when a corpus without the chosen type is opened', async () => {
    contentTypeInfo.value = [memo]
    const search = useSearchStore()
    search.filters.contentTypes = ['memo']
    contentTypeInfo.value = []
    await flushPromises()
    expect(search.filters.contentTypes).toEqual(['podcast_episode'])
  })
})
