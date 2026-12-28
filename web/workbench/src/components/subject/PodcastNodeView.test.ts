// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import PodcastNodeView from './PodcastNodeView.vue'
import { fetchCorpusEpisodes, fetchCorpusFeeds } from '../../api/corpusLibraryApi'
import { useShellStore } from '../../stores/shell'

vi.mock('../../api/corpusLibraryApi', () => ({
  fetchCorpusFeeds: vi.fn(),
  fetchCorpusEpisodes: vi.fn(),
}))

const feeds = {
  path: '/c',
  feeds: [
    { feed_id: 'nyt-daily', source_id: 'podcast:nyt-daily', display_title: 'Saffron Report', episode_count: 2 },
    {
      feed_id: 'other',
      source_id: 'podcast:other',
      display_title: 'Juniper Weekly',
      episode_count: 3,
      podcast_ns: {
        elements: [
          { tag: 'guid', attrs: {}, text: 'abc-123', children: [] },
          { tag: 'funding', attrs: { url: 'https://example.org/support' }, text: 'Support us', children: [] },
        ],
        fields: { podcast_guid: 'abc-123', funding: [{ url: 'https://example.org/support', text: 'Support us' }] },
      },
      podcast_ns_episode_tags: { transcript: 2, alternateEnclosure: 1 },
    },
  ],
}

describe('PodcastNodeView finds its show', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    const shell = useShellStore()
    shell.corpusPath = '/c'
    shell.healthStatus = 'ok'
    vi.mocked(fetchCorpusFeeds).mockReset().mockResolvedValue(feeds as never)
    vi.mocked(fetchCorpusEpisodes).mockReset().mockResolvedValue({ items: [] } as never)
  })

  it('by KG source id, which is not a slug of the title (GI 4.0 R3b)', async () => {
    // "podcast:nyt-daily" matches no title slug ("saffronreport"); the title match alone left it blank.
    mount(PodcastNodeView, { props: { subjectIdOverride: 'k:podcast:nyt-daily' } })
    await flushPromises()
    expect(fetchCorpusEpisodes).toHaveBeenCalledWith('/c', { feedId: 'nyt-daily', limit: 500 })
  })

  it('by title for a title-based id, until R3b', async () => {
    mount(PodcastNodeView, { props: { subjectIdOverride: 'g:podcast:juniper-weekly' } })
    await flushPromises()
    expect(fetchCorpusEpisodes).toHaveBeenCalledWith('/c', { feedId: 'other', limit: 500 })
  })

  it('shows the show\'s Podcasting 2.0 tags (RFC-136)', async () => {
    const w = mount(PodcastNodeView, { props: { subjectIdOverride: 'k:podcast:other' } })
    await flushPromises()
    expect(w.get('[data-testid="podcast-ns-fields"]').text()).toContain('podcast_guid')
    expect(w.get('[data-testid="podcast-ns-fields"]').text()).toContain('url: https://example.org/support · text: Support us')
    expect(w.get('[data-testid="podcast-ns-episode-tags"]').text()).toContain('transcript · 2 of 3')
    expect(w.get('[data-testid="podcast-ns-elements"]').text()).toContain('<podcast:funding url="https://example.org/support">Support us')
  })

  it('says so when a show has none', async () => {
    const w = mount(PodcastNodeView, { props: { subjectIdOverride: 'k:podcast:nyt-daily' } })
    await flushPromises()
    expect(w.find('[data-testid="podcast-ns-none"]').exists()).toBe(true)
  })
})
