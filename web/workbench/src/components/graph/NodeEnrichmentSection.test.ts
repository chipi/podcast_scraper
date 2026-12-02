// @vitest-environment happy-dom
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import { setActivePinia, createPinia } from 'pinia'
import NodeEnrichmentSection from './NodeEnrichmentSection.vue'
import { useShellStore } from '../../stores/shell'
import { useSubjectStore } from '../../stores/subject'
import { getCorpusEntitySignals } from '../../api/enrichmentApi'

// The node panel now fetches the lean, server-pre-filtered `/api/corpus/entity-signals` (one call)
// instead of downloading each full corpus envelope. The mock returns the flat `signals` shape
// (enricher -> { list_key: [...] }), already filtered to the focused entity.
vi.mock('../../api/enrichmentApi', () => ({
  getCorpusEntitySignals: vi.fn(),
}))
const fetchShownLabels = vi.hoisted(() => vi.fn())
vi.mock('../../api/graphLabelsApi', () => ({ fetchShownLabels }))

const getSignals = vi.mocked(getCorpusEntitySignals)

/** Resolve one above-chance co-occurrence pair touching `topicId`, everything else empty. */
function cooccurrenceFor(topicId: string) {
  getSignals.mockResolvedValue({
    topic_cooccurrence_corpus: {
      pairs: [{ topic_a_id: topicId, topic_b_id: 'topic:ml', topic_b_label: 'ML', episode_count: 3, lift: 2.5 }],
    },
  } as never)
}

async function mountFor(props: { nodeId: string; nodeType: string }) {
  const w = mount(NodeEnrichmentSection, { props })
  useShellStore().corpusPath = '/corpus'
  // The watcher fires immediately, but corpusPath was empty on that first pass;
  // nudge a re-load now that the corpus is set, then flush the async chain.
  await w.setProps({ nodeId: props.nodeId + ' ' }) // change → reload
  await w.setProps({ nodeId: props.nodeId })
  for (let i = 0; i < 6; i++) await w.vm.$nextTick()
  return w
}

/** Last boolean the component emitted on `has-content`. */
function lastHasContent(w: ReturnType<typeof mount>): boolean | undefined {
  const events = w.emitted('has-content') as Array<[boolean]> | undefined
  return events?.at(-1)?.[0]
}

describe('NodeEnrichmentSection — has-content reporting', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    getSignals.mockReset()
    fetchShownLabels.mockReset()
    fetchShownLabels.mockResolvedValue({})
  })

  it('emits has-content=true for a topic that has a co-occurrence signal', async () => {
    cooccurrenceFor('topic:ai')
    const w = await mountFor({ nodeId: 'topic:ai', nodeType: 'topic' })
    expect(lastHasContent(w)).toBe(true)
  })

  it('emits has-content=false for a topic with no matching signals', async () => {
    cooccurrenceFor('topic:something-else')
    const w = await mountFor({ nodeId: 'topic:ai', nodeType: 'topic' })
    expect(lastHasContent(w)).toBe(false)
  })

  it('emits has-content=false for an unsupported node type', async () => {
    getSignals.mockResolvedValue({} as never)
    const w = await mountFor({ nodeId: 'org:acme', nodeType: 'org' })
    expect(lastHasContent(w)).toBe(false)
  })
})

// The has-content tests above prove the signal LOADS; these prove the rendered
// VALUE is correct (co-occurs ranking, no per-person grounding, co-appears order).
describe('NodeEnrichmentSection — renders the signal values', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    getSignals.mockReset()
    fetchShownLabels.mockReset()
    fetchShownLabels.mockResolvedValue({})
  })

  it('renders the co-occurring topic with its lift for a topic', async () => {
    cooccurrenceFor('topic:ai')
    const w = await mountFor({ nodeId: 'topic:ai', nodeType: 'topic' })
    const row = w.find('[data-testid="node-enrichment-cooccurrence-lift"]')
    expect(row.exists()).toBe(true)
    expect(row.text()).toContain('ML')
    expect(row.text()).toContain('2.5×')
  })

  it('names a co-occurring topic the envelope left unnamed from the rows, and opens each with its label', async () => {
    getSignals.mockResolvedValue({
      topic_cooccurrence_corpus: {
        pairs: [
          { topic_a_id: 'topic:ai', topic_b_id: 'topic:ml', topic_b_label: 'ML', episode_count: 3, lift: 2.5 },
          { topic_a_id: 'topic:ai', topic_b_id: 'topic:integration-technology', episode_count: 2, lift: 2.0 },
          { topic_a_id: 'topic:ai', topic_b_id: 'topic:nowhere', episode_count: 2, lift: 1.5 },
        ],
      },
    } as never)
    fetchShownLabels.mockResolvedValue({ 'topic:integration-technology': 'technology integration' })
    const w = await mountFor({ nodeId: 'topic:ai', nodeType: 'topic' })
    await flushPromises()
    expect(fetchShownLabels).toHaveBeenLastCalledWith(['topic:integration-technology', 'topic:nowhere'])
    const chips = w.findAll('[data-testid="node-enrichment-cooccurrence-lift"] button')
    // A topic neither the envelope nor the rows name is left out: an id is never a name.
    expect(chips.map((c) => c.text().split('·')[0])).toEqual(['ML', 'technology integration'])
    const subject = useSubjectStore()
    await chips[1].trigger('click')
    expect(subject.graphNodeCyId).toBe('topic:integration-technology')
    expect(subject.graphNodeUiLabel).toBe('technology integration')
  })

  it('does NOT render a per-person grounding rate — the metric is per-episode (#1927)', async () => {
    // Replaces a test that asserted an 85% badge on a person card. grounding_rate was per-Person
    // and returned exactly 1.0 for all 689 people in the real corpus: an insight is grounded
    // exactly when a supporting quote exists, and the quote carries the speaker, so an ungrounded
    // insight has no speaker and the denominator could only ever equal the numerator. The badge
    // could never have shown anything but 100%. The metric is per-EPISODE now and appears on the
    // Show rail; a person card has nothing to show.
    getSignals.mockResolvedValue({
      grounding_rate: {
        persons: [
          { person_id: 'person:alice', grounded_insights: 17, total_insights: 20, rate: 0.85 },
        ],
      },
    } as never)
    const w = await mountFor({ nodeId: 'person:alice', nodeType: 'person' })
    expect(w.find('[data-testid="node-enrichment-grounding"]').exists()).toBe(false)
  })

  it('renders co-appearance chips sorted by shared-episode count for a person', async () => {
    getSignals.mockResolvedValue({
      guest_coappearance: {
        pairs: [
          { person_a_id: 'person:alice', person_b_id: 'person:bob', person_b_name: 'Bob', episode_count: 4 },
          { person_a_id: 'person:amy', person_b_id: 'person:alice', person_a_name: 'Amy', episode_count: 9 },
        ],
      },
    } as never)
    const w = await mountFor({ nodeId: 'person:alice', nodeType: 'person' })
    const co = w.find('[data-testid="node-enrichment-coappearance"]')
    expect(co.exists()).toBe(true)
    const chips = co.findAll('button')
    // Sorted by episode_count desc: Amy (9) before Bob (4).
    expect(chips[0].text()).toContain('Amy')
    expect(chips[0].text()).toContain('9')
    expect(chips[1].text()).toContain('Bob')
    expect(chips[1].text()).toContain('4')
  })
})

describe('NodeEnrichmentSection registered rows', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    getSignals.mockReset()
    fetchShownLabels.mockReset()
    fetchShownLabels.mockResolvedValue({})
  })

  it('renders a registered topic row first with the signals, and counts it for has-content', async () => {
    const { nodeEnrichmentRows } = await import('../../extensions')
    nodeEnrichmentRows.register({
      id: 'extra',
      kind: 'topic',
      placement: 'first',
      hasContent: (signals) => 'extra_signal' in signals,
      component: {
        props: ['nodeId', 'signals'],
        template: '<p data-testid="extra-row">{{ nodeId }} {{ signals?.extra_signal }}</p>',
      },
    })
    getSignals.mockResolvedValue({ extra_signal: 7 } as never)
    const w = await mountFor({ nodeId: 'topic:a', nodeType: 'Topic' })
    expect(w.get('[data-testid="extra-row"]').text()).toBe('topic:a 7')
    expect(lastHasContent(w)).toBe(true)
    expect(w.text()).not.toContain('No enrichment signals for this topic.')
    nodeEnrichmentRows.reset()
  })
})
