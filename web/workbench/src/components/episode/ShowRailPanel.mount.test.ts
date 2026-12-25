// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'

import { defineComponent, h } from 'vue'
import ShowRailPanel from './ShowRailPanel.vue'
import { showRailSections } from '../../extensions'
import { useArtifactsStore } from '../../stores/artifacts'
import { useShellStore } from '../../stores/shell'
import { useSubjectStore } from '../../stores/subject'
import { corpusGraphBaselineLoaderKey } from '../../corpusGraphBaseline'

/**
 * UXS-015 / RFC-104 — the Show rail panel. Reads subject.feedId (set by focusShow),
 * re-fetches the feed (header) + episodes, and opens an episode via focusEpisode
 * (which pushes the show onto the Back stack).
 */

function res(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const FEED = {
  feed_id: 'alpha',
  display_title: 'Alpha Show',
  episode_count: 2,
  description: 'A great show.',
  rss_url: 'http://x/rss.xml',
  image_url: 'http://x/art.jpg',
}
const EPISODES = [
  {
    metadata_relative_path: 'metadata/a1.metadata.json',
    feed_id: 'alpha',
    episode_id: 'episode:a1',
    episode_title: 'Alpha Episode One',
    publish_date: '2026-06-01',
    summary_preview: 'The full recap for episode one goes here.',
    has_gi: true,
    has_kg: true,
    kg_relative_path: 'metadata/a1.kg.json',
    cil_digest_topics: [
      { topic_id: 'topic:ai', label: 'AI', in_topic_cluster: true },
      { topic_id: 'topic:policy', label: 'policy', in_topic_cluster: false },
    ],
  },
  {
    metadata_relative_path: 'metadata/a2.metadata.json',
    feed_id: 'alpha',
    episode_id: 'episode:a2',
    episode_title: 'Alpha Episode Two',
    publish_date: '2026-05-01',
  },
]

const SIGNALS = {
  path: '/corpus',
  feed_id: 'alpha',
  episode_count: 2,
  top_topics: [
    { topic_id: 'topic:ai', label: 'AI', episode_count: 2 },
    { topic_id: 'topic:ethics', label: 'Ethics', episode_count: 1 },
  ],
  key_people: [{ person_id: 'person:jane', name: 'Jane Doe', episode_count: 2 }],
  recurring_guests: [{ person_id: 'person:jane', name: 'Jane Doe', episode_count: 2 }],
  // `anchor_topic_id` is the routable click target (#2115). The `thc:` id is label-derived and is
  // NOT a node in the loaded graph, so a fixture without the anchor encodes the pre-#2115 shape —
  // which is how the viewer went on routing with `storyline_id` unnoticed.
  dominant_storylines: [
    { storyline_id: 'thc:ai-stuff', label: 'AI stuff', topic_count: 3, anchor_topic_id: 'topic:ai' },
  ],
  trending_topics: [{ topic_id: 'topic:ai', label: 'AI', velocity: 2.5, episode_count: 2 }],
  grounding: { grounded_insights: 8, total_insights: 10, rate: 0.8, episode_count: 3 },
  // #1932 — the technical-interview-show shape in miniature: a show that keeps returning to the
  // same pair.
  connectivity: {
    recurring_pairs: 3,
    recurring_pair_rate: 1.5,
    episodes_scanned: 2,
    top_recurring_pairs: [
      {
        topic_a_id: 'topic:ai',
        topic_b_id: 'topic:ethics',
        topic_a_label: 'AI',
        topic_b_label: 'Ethics',
        episode_count: 2,
      },
    ],
  },
}

let lastEpisodesUrl = ''

function stubApi(
  nextCursor: string | null = null,
  signals: unknown = SIGNALS,
  feeds: unknown[] = [FEED],
): void {
  lastEpisodesUrl = ''
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.includes('/api/corpus/feed-signals')) return res(signals)
      if (url.includes('/api/corpus/feeds')) return res({ path: '/corpus', feeds })
      if (url.includes('/api/corpus/episodes')) {
        lastEpisodesUrl = url
        return res({ path: '/corpus', feed_id: 'alpha', items: EPISODES, next_cursor: nextCursor })
      }
      return res({}, 404)
    }),
  )
}

beforeEach(() => {
  setActivePinia(createPinia())
  useShellStore().corpusPath = '/corpus'
  useSubjectStore().focusShow('alpha', { uiTitle: 'Alpha Show' })
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('ShowRailPanel — language badge (V2-C.1)', () => {
  const OTHER = { feed_id: 'beta', display_title: 'Beta', episode_count: 1, language: 'es' }

  it('labels the show when the corpus spans more than one language', async () => {
    stubApi(null, SIGNALS, [{ ...(FEED as object), language: 'en-US' }, OTHER])
    const w = mount(ShowRailPanel)
    await flushPromises()
    const badge = w.find('[data-testid="show-rail-panel"] [data-testid="language-badge"]')
    expect(badge.attributes('data-lang')).toBe('en')
  })

  it('shows no badge in a single-language corpus (FR7.5)', async () => {
    stubApi(null, SIGNALS, [{ ...(FEED as object), language: 'en' }, { ...OTHER, language: 'en' }])
    const w = mount(ShowRailPanel)
    await flushPromises()
    expect(w.find('[data-testid="language-badge"]').exists()).toBe(false)
  })
})

describe('ShowRailPanel — header + episodes', () => {
  it('renders the show header (title, count, RSS) from the feed', async () => {
    stubApi()
    const w = mount(ShowRailPanel)
    await flushPromises()

    const panel = w.find('[data-testid="show-rail-panel"]')
    expect(panel.text()).toContain('Alpha Show')
    expect(panel.text()).toContain('2 episodes')
    expect(w.find('a[href="http://x/rss.xml"]').exists()).toBe(true)
  })

  it("shows a translated show's original name under the header, and none for an English one (#2776)", async () => {
    stubApi(null, SIGNALS, [{ ...(FEED as object), title_original: 'Alfa Programa' }])
    const w = mount(ShowRailPanel)
    await flushPromises()
    const header = w.find('[data-testid="show-rail-header-original"]')
    expect(header.text()).toContain('Original show name: Alfa Programa')

    stubApi()
    const english = mount(ShowRailPanel)
    await flushPromises()
    expect(english.find('[data-testid="show-rail-header-original"] [data-testid="original-text"]').exists()).toBe(false)
  })

  it("shows a translated show's original description under its English one, and none for an English one", async () => {
    stubApi(null, SIGNALS, [
      { ...(FEED as object), description: 'A weekly look.', description_original: 'Una mirada semanal.' },
    ])
    const w = mount(ShowRailPanel)
    await flushPromises()
    const original = w.find('[data-testid="show-rail-description-original"]')
    expect(original.text()).toContain('Original show description: Una mirada semanal.')

    stubApi()
    const english = mount(ShowRailPanel)
    await flushPromises()
    expect(english.find('[data-testid="show-rail-description-original"] [data-testid="original-text"]').exists()).toBe(false)
  })

  it('lists the show episodes with the KG badge, and no GI badge of its own', async () => {
    stubApi()
    const w = mount(ShowRailPanel)
    await flushPromises()

    expect(w.find('[data-testid="show-rail-episode-0"]').text()).toContain('Alpha Episode One')
    expect(w.find('[data-testid="show-rail-episode-1"]').text()).toContain('Alpha Episode Two')
    // The KG badge is a sibling of the (clickable) title area, not nested inside it.
    const badges = w.findAll('[data-testid="show-rail-panel"] li span.rounded')
    expect(badges.map((b) => b.text())).toEqual(['KG'])
  })

  it('opens an episode via subject.focusEpisode (Back-to-show set up)', async () => {
    stubApi()
    const subject = useSubjectStore()
    const spy = vi.spyOn(subject, 'focusEpisode')
    const w = mount(ShowRailPanel)
    await flushPromises()

    await w.find('[data-testid="show-rail-episode-0"]').trigger('click')
    expect(spy).toHaveBeenCalledWith('metadata/a1.metadata.json', {
      uiTitle: 'Alpha Episode One',
      episodeId: 'episode:a1',
    })
    // focusEpisode from a show pushes Back history.
    expect(subject.kind).toBe('episode')
    expect(subject.canGoBack).toBe(true)
  })

  it('shows Load more only when a cursor is present', async () => {
    stubApi('cursor-2')
    const w = mount(ShowRailPanel)
    await flushPromises()
    expect(w.find('[data-testid="show-rail-load-more"]').exists()).toBe(true)
  })
})

describe('ShowRailPanel — show signals', () => {
  it('renders top topics + key people with episode counts', async () => {
    stubApi()
    const w = mount(ShowRailPanel)
    await flushPromises()

    const sig = w.find('[data-testid="show-rail-signals"]')
    expect(sig.exists()).toBe(true)
    const topics = w.findAll('[data-testid="show-rail-topic"]')
    expect(topics.map((t) => t.text().replace(/\s+/g, ' '))).toEqual(['AI · 2', 'Ethics · 1'])
    const people = w.findAll('[data-testid="show-rail-person"]')
    expect(people.map((p) => p.text().replace(/\s+/g, ' '))).toEqual(['Jane Doe · 2'])
  })

  it('opens a topic chip via subject.focusTopic (Back-to-show set up)', async () => {
    stubApi()
    const subject = useSubjectStore()
    const spy = vi.spyOn(subject, 'focusTopic')
    const w = mount(ShowRailPanel)
    await flushPromises()

    await w.findAll('[data-testid="show-rail-topic"]')[0].trigger('click')
    expect(spy).toHaveBeenCalledWith('topic:ai', { uiTitle: 'AI' })
    expect(subject.kind).toBe('graph-node')
    expect(subject.canGoBack).toBe(true)
  })

  it('opens a person chip via subject.focusPerson', async () => {
    stubApi()
    const subject = useSubjectStore()
    const spy = vi.spyOn(subject, 'focusPerson')
    const w = mount(ShowRailPanel)
    await flushPromises()

    await w.find('[data-testid="show-rail-person"]').trigger('click')
    expect(spy).toHaveBeenCalledWith('person:jane')
  })

  it('renders the enrichment aggregates: themes, trending, recurring guests', async () => {
    stubApi()
    const w = mount(ShowRailPanel)
    await flushPromises()

    // Grounding is GI: a downstream signals section renders it, this viewer does not.
    expect(w.find('[data-testid="show-rail-grounding"]').exists()).toBe(false)
    expect(w.get('[data-testid="show-rail-theme"]').text().replace(/\s+/g, ' ')).toBe('AI stuff · 3')
    expect(w.get('[data-testid="show-rail-trending"]').text()).toContain('2.5×')
    expect(w.get('[data-testid="show-rail-recurring"]').text().replace(/\s+/g, ' ')).toBe(
      'Jane Doe · 2',
    )
  })

  it('renders feed connectivity — the rate, the counts, and WHAT the show returns to', async () => {
    /**
     * #1932. This is the number that decides whether ingesting more of a show will compound,
     * which no episode count can answer: measured across the corpus, recurring topic pairs
     * separate shows by FORMAT (a technical interview show 51 pairs / 41 episodes; a narrative news
     * show 1 / 70), not by size. The server had been computing and sending it with nothing
     * rendering it.
     *
     * The PAIRS matter as much as the score — a bare "1.50" is unreadable, and the operator's
     * actual question is "returns to WHAT?".
     */
    stubApi()
    const w = mount(ShowRailPanel)
    await flushPromises()

    const text = w.get('[data-testid="show-rail-connectivity"]').text().replace(/\s+/g, ' ')
    expect(text).toContain('1.50 pairs/episode')
    expect(text).toContain('3 recurring')
    expect(text).toContain('2 scanned')
    expect(text).toContain('AI + Ethics')
  })

  it('hides connectivity when the corpus has none, rather than showing a zero', async () => {
    // A show with no theme-cluster/co-occurrence coverage yet must not read as "scored 0.00" —
    // absent evidence and measured-zero look identical to an operator and mean opposite things.
    stubApi(null, { ...SIGNALS, connectivity: null })
    const w = mount(ShowRailPanel)
    await flushPromises()
    expect(w.find('[data-testid="show-rail-connectivity"]').exists()).toBe(false)
  })

  it('opens a trending chip via subject.focusTopic', async () => {
    stubApi()
    const subject = useSubjectStore()
    const spy = vi.spyOn(subject, 'focusTopic')
    const w = mount(ShowRailPanel)
    await flushPromises()
    await w.get('[data-testid="show-rail-trending"]').trigger('click')
    expect(spy).toHaveBeenCalledWith('topic:ai', { uiTitle: 'AI' })
  })

  // The theme-chip navigation test that lived here asserted `focusTopic('thc:ai-stuff')` — it
  // pinned the BUG. The `thc:` id is label-derived and is not a routable node, so it opened an
  // empty or misidentified panel. #2115 added `anchor_topic_id` for this and the player adopted it;
  // the viewer did not, and this test defended the old behaviour rather than catching it
  // (cross-surface review 2026-09-18). Replaced by the two anchor tests at the end of this file.

  it('a show whose only signal is grounding shows no signals block here', async () => {
    stubApi(null, {
      path: '/corpus',
      feed_id: 'alpha',
      episode_count: 1,
      grounding: SIGNALS.grounding,
    })
    const w = mount(ShowRailPanel)
    await flushPromises()
    expect(w.find('[data-testid="show-rail-signals"]').exists()).toBe(false)
  })

  it('hides the signals block when the feed has no topics or people', async () => {
    stubApi(null, { path: '/corpus', feed_id: 'alpha', episode_count: 0, top_topics: [], key_people: [] })
    const w = mount(ShowRailPanel)
    await flushPromises()
    expect(w.find('[data-testid="show-rail-signals"]').exists()).toBe(false)
  })
})

describe('ShowRailPanel — episode rows, sort, graph', () => {
  it('shows each episode full summary, and leaves the topic pills to a row section', async () => {
    stubApi()
    const w = mount(ShowRailPanel)
    await flushPromises()

    expect(w.get('[data-testid="show-rail-episode-0"]').text()).toContain(
      'The full recap for episode one',
    )
    expect(w.find('[data-testid="show-rail-episode-pills-0"]').exists()).toBe(false)
    // The request still carries with_cil_topics: a downstream row section renders the pills.
    expect(lastEpisodesUrl).toContain('with_cil_topics=true')
  })

  it('the sort control refetches episodes oldest-first', async () => {
    stubApi()
    const w = mount(ShowRailPanel)
    await flushPromises()
    expect(lastEpisodesUrl).toContain('sort=newest')

    await w.get('[data-testid="show-rail-sort-oldest"]').trigger('click')
    await flushPromises()
    expect(lastEpisodesUrl).toContain('sort=oldest')
  })

  it('the graph icon switches to Graph and loads the show KGs', async () => {
    stubApi()
    const artifacts = useArtifactsStore()
    const spy = vi.spyOn(artifacts, 'appendRelativeArtifacts').mockResolvedValue(undefined)
    const w = mount(ShowRailPanel)
    await flushPromises()

    await w.get('[data-testid="show-rail-open-graph"]').trigger('click')
    await flushPromises()
    expect(w.emitted('switch-main-tab')![0]).toEqual(['graph'])
    expect(spy).toHaveBeenCalledWith(['metadata/a1.kg.json'])
  })

  it('on the first Graph visit the baseline loads BEFORE the show is added, so it is not replaced', async () => {
    // Appended first, the show's graphs were then replaced by the first-visit baseline load:
    // one of a show's four episodes drawn among the 32 auto-loaded (viewer e2e audit 2026-10-05).
    stubApi()
    const artifacts = useArtifactsStore()
    const order: string[] = []
    vi.spyOn(artifacts, 'appendRelativeArtifacts').mockImplementation(async () => {
      order.push('append-show')
    })
    const baseline = vi.fn(async () => {
      order.push('baseline')
    })
    const w = mount(ShowRailPanel, {
      global: { provide: { [corpusGraphBaselineLoaderKey as symbol]: baseline } },
    })
    await flushPromises()

    await w.get('[data-testid="show-rail-open-graph"]').trigger('click')
    await flushPromises()
    expect(order).toEqual(['baseline', 'append-show'])
    // ...and the pick is MANUAL, so a later corpus sync (lens auto-widen) cannot replace it.
    expect(artifacts.manualGraphSelection).toBe(true)
  })

  /**
   * The theme chip had no test at all, which is how it kept routing on the unstable `thc:` id for
   * three commits after the backend added the anchor (cross-surface review 2026-09-18).
   */
  it('a theme chip opens its ANCHOR topic, never the thc: theme id', async () => {
    stubApi()
    const w = mount(ShowRailPanel)
    await flushPromises()

    const subject = useSubjectStore()
    const focus = vi.spyOn(subject, 'focusTopic')
    await w.find('[data-testid="show-rail-theme"]').trigger('click')

    // The theme's label names the theme, not its anchor topic, so it is not passed as the topic's.
    expect(focus).toHaveBeenCalledWith('topic:ai', undefined)
    // The thc: id is not a routable node — focusing it opens an empty or misidentified panel.
    expect(focus).not.toHaveBeenCalledWith('thc:ai-stuff')
  })

  it('a theme with no anchor is disabled rather than opening nothing', async () => {
    stubApi(null, {
      ...SIGNALS,
      dominant_storylines: [{ storyline_id: 'thc:orphan', label: 'Orphan', topic_count: 1 }],
    })
    const w = mount(ShowRailPanel)
    await flushPromises()

    const chip = w.find('[data-testid="show-rail-theme"]')
    expect(chip.exists()).toBe(true)
    // Matches the player, which disables the chip on a missing anchor rather than offering a tap
    // that silently does nothing.
    expect(chip.attributes('disabled')).toBeDefined()
  })
})

describe('ShowRailPanel — showRailSections', () => {
  afterEach(() => showRailSections.reset())

  const signalsSection = defineComponent({
    props: { signals: { type: Object, required: true }, feedId: String },
    setup(p) {
      return () => h('div', { 'data-testid': 'ext-signals' }, `${p.feedId}:${p.signals.episode_count}`)
    },
  })
  const rowSection = defineComponent({
    props: { episode: { type: Object, required: true }, index: Number },
    setup(p) {
      return () => h('span', { 'data-testid': `ext-row-${p.index}` }, String(p.episode.episode_id))
    },
  })

  it('renders a signals section in the signals block and a row section under each episode', async () => {
    showRailSections.register({ id: 's', region: 'signals', component: signalsSection })
    showRailSections.register({ id: 'r', region: 'episode-row', component: rowSection })
    stubApi()
    const w = mount(ShowRailPanel)
    await flushPromises()
    expect(w.find('[data-testid="show-rail-signals"] [data-testid="ext-signals"]').text()).toBe(
      'alpha:2',
    )
    expect(w.find('[data-testid="ext-row-0"]').text()).toBe('episode:a1')
    expect(w.find('[data-testid="ext-row-1"]').text()).toBe('episode:a2')
  })

  it('shows the signals block for a show whose only signal is an extension one', async () => {
    showRailSections.register({
      id: 's',
      region: 'signals',
      component: signalsSection,
      hasContent: (s) => 'extra' in s,
    })
    stubApi(null, { path: '/corpus', feed_id: 'alpha', episode_count: 0, extra: { rate: 1 } })
    const w = mount(ShowRailPanel)
    await flushPromises()
    expect(w.find('[data-testid="show-rail-signals"] [data-testid="ext-signals"]').exists()).toBe(
      true,
    )
  })
})
