// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'

/**
 * UXS-015 / RFC-104 — the Library tab mode toggle. Verifies Episodes is the
 * default, the toggle switches modes, and the choice persists to localStorage.
 *
 * The child views are module-mocked (not just render-stubbed): the real
 * LibraryView.vue is ~900 lines with no own test, so a static stub would still
 * pull it into v8's "imported by a test" coverage scope and tank the headline
 * function %. vi.mock keeps the real module off the graph entirely.
 */
vi.mock('./LibraryView.vue', () => ({
  default: { name: 'LibraryView', template: '<div data-testid="library-view-stub" />' },
}))
vi.mock('./ShowsBrowse.vue', () => ({
  default: { name: 'ShowsBrowse', template: '<div data-testid="shows-browse-stub" />' },
}))
vi.mock('./LibraryNewsList.vue', () => ({
  default: { name: 'LibraryNewsList', template: '<div data-testid="news-list-stub" />' },
}))
vi.mock('./NewsPublishersView.vue', () => ({
  default: { name: 'NewsPublishersView', template: '<div data-testid="news-publishers-stub" />' },
}))

// Imported after the mocks so LibraryTab picks up the mocked children.
import LibraryTab from './LibraryTab.vue'
import { useShellStore } from '../../stores/shell'
import { nextTick } from 'vue'
import { contentTypeInfo } from '../../utils/contentTypes'

const STORAGE_KEY = 'workbench.library.mode'

const storage = new Map<string, string>()
vi.stubGlobal('localStorage', {
  getItem: (k: string) => storage.get(k) ?? null,
  setItem: (k: string, v: string) => storage.set(k, v),
  removeItem: (k: string) => storage.delete(k),
})

function mountTab() {
  return mount(LibraryTab)
}

beforeEach(() => {
  setActivePinia(createPinia())
  storage.clear()
})

afterEach(() => {
  storage.clear()
})

describe('LibraryTab — mode toggle + persistence', () => {
  it('defaults to Episodes mode (status quo; Shows is opt-in — PRD-044 OQ1)', () => {
    const w = mountTab()
    expect(w.find('[data-testid="library-mode-episodes"]').attributes('aria-pressed')).toBe('true')
    expect(w.html()).toContain('library-view-stub')
    expect(w.html()).not.toContain('shows-browse-stub')
  })

  it('switches to Shows and persists the choice', async () => {
    const w = mountTab()
    await w.find('[data-testid="library-mode-shows"]').trigger('click')

    expect(w.find('[data-testid="library-mode-shows"]').attributes('aria-pressed')).toBe('true')
    expect(w.html()).toContain('shows-browse-stub')
    expect(localStorage.getItem(STORAGE_KEY)).toBe('shows')
  })

  it('switches back to Episodes', async () => {
    const w = mountTab()
    await w.find('[data-testid="library-mode-shows"]').trigger('click')
    await w.find('[data-testid="library-mode-episodes"]').trigger('click')

    expect(w.html()).toContain('library-view-stub')
    expect(localStorage.getItem(STORAGE_KEY)).toBe('episodes')
  })

  it('restores the persisted Shows mode on a fresh mount', () => {
    localStorage.setItem(STORAGE_KEY, 'shows')
    const w = mountTab()
    expect(w.find('[data-testid="library-mode-shows"]').attributes('aria-pressed')).toBe('true')
    expect(w.html()).toContain('shows-browse-stub')
  })

  it('forwards the switch-main-tab event from the episodes view', async () => {
    const w = mountTab()
    // Episodes is the default → LibraryView is mounted. It emits switch-main-tab;
    // LibraryTab must re-emit it to App.vue.
    w.findComponent({ name: 'LibraryView' }).vm.$emit('switch-main-tab', 'graph')
    await w.vm.$nextTick()
    expect(w.emitted('switch-main-tab')?.[0]).toEqual(['graph'])
  })
})

describe('LibraryTab — source first, then view (UXS-019)', () => {
  function withNews() {
    const shell = useShellStore()
    shell.contentTypes = ['podcast_episode', 'news_article']
    return shell
  }

  it('shows no source row without news', () => {
    const w = mountTab()
    expect(w.find('[data-testid="library-mode-news"]').exists()).toBe(false)
    expect(w.find('[data-testid="library-mode-shows"]').exists()).toBe(true)
  })

  it('News swaps the view row for Publishers and Articles, Articles first', async () => {
    withNews()
    const w = mountTab()
    expect(w.find('[data-testid="library-mode-podcasts"]').attributes('aria-selected')).toBe('true')
    await w.get('[data-testid="library-mode-news"]').trigger('click')
    expect(w.find('[data-testid="library-mode-shows"]').exists()).toBe(false)
    expect(w.get('[data-testid="library-view-articles"]').attributes('aria-pressed')).toBe('true')
    expect(w.html()).toContain('news-list-stub')
    await w.get('[data-testid="library-view-publishers"]').trigger('click')
    expect(w.html()).toContain('news-publishers-stub')
    await w.get('[data-testid="library-mode-podcasts"]').trigger('click')
    expect(w.html()).toContain('library-view-stub')
  })

  it('a news link opens Articles even when the saved Podcasts view is Shows', async () => {
    // Walk finding 5 (2026-12-10): Digest's "See all in Library" landed on Shows.
    localStorage.setItem(STORAGE_KEY, 'shows')
    const shell = withNews()
    const w = mountTab()
    expect(w.html()).toContain('shows-browse-stub')
    shell.libraryNewsView = 'publishers'
    shell.openLibraryNews('org:other-wire')
    await w.vm.$nextTick()
    expect(w.html()).toContain('news-list-stub')
    expect(w.html()).not.toContain('shows-browse-stub')
    expect(shell.libraryNewsPublisherId).toBe('org:other-wire')
  })

  it('falls back to Podcasts when the corpus loses its news', async () => {
    const shell = withNews()
    shell.libraryMode = 'news'
    const w = mountTab()
    shell.contentTypes = ['podcast_episode']
    await w.vm.$nextTick()
    expect(shell.libraryMode).toBe('podcasts')
    expect(w.html()).toContain('library-view-stub')
  })
})

describe('LibraryTab with an extension type (#2850)', () => {
  const memo = { name: 'memo', label: 'Memos', card_kind: 'memo', catalogued: true, searchable: true }

  afterEach(() => {
    contentTypeInfo.value = []
  })

  it('offers a source for each catalogued type the corpus holds and lists it', async () => {
    contentTypeInfo.value = [memo, { ...memo, name: 'note', label: 'Notes', catalogued: false }]
    const w = mountTab()
    expect(w.findAll('[data-testid="library-mode"] button').map((b) => b.text())).toEqual([
      'Podcasts',
      'Memos',
    ])
    await w.get('[data-testid="library-mode-memo"]').trigger('click')
    expect(useShellStore().libraryMode).toBe('memo')
    expect(w.find('[data-testid="library-type-list"]').exists()).toBe(true)
    expect(w.find('[data-testid="library-view-stub"]').exists()).toBe(false)
  })

  it('goes back to Podcasts, with no source row, on a corpus without such a type', async () => {
    contentTypeInfo.value = [memo]
    const shell = useShellStore()
    shell.libraryMode = 'memo'
    const w = mountTab()
    contentTypeInfo.value = []
    await nextTick()
    expect(shell.libraryMode).toBe('podcasts')
    expect(w.find('[data-testid="library-mode"]').exists()).toBe(false)
  })
})
