// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import NewsPublishersView from './NewsPublishersView.vue'
import { fetchNewsPublishers } from '../../api/newsApi'
import { useShellStore } from '../../stores/shell'

vi.mock('../../api/newsApi', () => ({ fetchNewsPublishers: vi.fn() }))

const DE = { id: 'org:daily-example', name: 'Daily Example', domain: 'dailyexample.test' }
const OW = { id: 'org:other-wire', name: 'Other Wire', domain: 'otherwire.test' }

describe('NewsPublishersView (the Library, News, Publishers)', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    useShellStore().corpusPath = '/c'
    vi.mocked(fetchNewsPublishers).mockReset()
  })

  it('lists each publisher with its article count, in the order the route gives', async () => {
    vi.mocked(fetchNewsPublishers).mockResolvedValue({
      path: '/c',
      publishers: [
        { ...DE, items: 3, latest_published_at: null },
        { ...OW, items: 1, latest_published_at: null },
      ],
      unattributed: 2,
    })
    const w = mount(NewsPublishersView)
    await flushPromises()
    expect(w.findAll('[data-testid="news-publisher-name"]').map((n) => n.text())).toEqual([
      'Daily Example',
      'Other Wire',
    ])
    expect(w.findAll('[data-testid="news-publisher-count"]').map((n) => n.text())).toEqual([
      '3 articles',
      '1 article',
    ])
    expect(w.get('[data-testid="news-publishers-unattributed"]').text()).toContain('2 articles')
    expect(w.find('[data-testid="news-publishers-via"]').exists()).toBe(false)
  })

  it('lists the aggregators apart, their items also counted under the publishers (item 6, D7 a)', async () => {
    vi.mocked(fetchNewsPublishers).mockResolvedValue({
      path: '/c',
      publishers: [{ ...OW, items: 2, latest_published_at: null }],
      unattributed: 0,
      via: [{ id: 'org:hacker-news', name: 'Hacker News', items: 1 }],
    })
    const w = mount(NewsPublishersView)
    await flushPromises()
    expect(w.get('[data-testid="news-publishers-via"]').text()).toContain('Hacker News 1 article')
    expect(w.findAll('[data-testid="news-publisher-count"]').map((n) => n.text())).toEqual(['2 articles'])
  })

  it('a card opens Articles on that publisher', async () => {
    vi.mocked(fetchNewsPublishers).mockResolvedValue({
      path: '/c',
      publishers: [{ ...OW, items: 1 }],
      unattributed: 0,
    })
    const shell = useShellStore()
    shell.libraryNewsView = 'publishers'
    const w = mount(NewsPublishersView)
    await flushPromises()
    await w.get('[data-testid="news-publisher-card-org:other-wire"]').trigger('click')
    expect(shell.libraryNewsPublisherId).toBe('org:other-wire')
    expect(shell.libraryNewsView).toBe('articles')
  })

  it('says so when the route fails', async () => {
    vi.mocked(fetchNewsPublishers).mockRejectedValue(new Error('HTTP 500'))
    const w = mount(NewsPublishersView)
    await flushPromises()
    expect(w.get('[data-testid="news-publishers-error"]').text()).toContain('HTTP 500')
  })
})
