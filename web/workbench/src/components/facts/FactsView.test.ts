// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import FactsView from './FactsView.vue'
import { decideFact, fetchFacts, type Fact } from '../../api/factsApi'

import {
  fetchKnowledgeDatasets,
  fetchKnowledgeThing,
  fetchKnowledgeTypes,
  fetchStatedFacts,
  type StatedFact,
} from '../../api/knowledgeApi'
import { useKnowledgeStore } from '../../stores/knowledge'

vi.mock('../../api/knowledgeApi', () => ({
  fetchStatedFacts: vi.fn(),
  fetchKnowledgeDatasets: vi.fn(),
  fetchKnowledgeThing: vi.fn(),
  fetchKnowledgeTypes: vi.fn(),
}))
vi.mock('../../api/factsApi', () => ({ fetchFacts: vi.fn(), decideFact: vi.fn() }))

function fact(id: number, over: Partial<Fact> = {}): Fact {
  return {
    id,
    type: 'needs',
    from: 'The mill',
    to: 'the river',
    held: null,
    quote: 'The mill needs the river',
    before: 'It is dry. ',
    after: ', said Ann.',
    speakers: ['Ann', 'Bob'],
    start_ms: 3_725_000,
    item: { id: 'episode:1', title: 'Mills', slug: 'mills', published_at: '2026-01-02T00:00:00Z' },
    source: { id: 'podcast:s', title: 'The Show' },
    method: 'm-1',
    checker: 'right',
    decided: null,
    reviewer: null,
    reason: null,
    ...over,
  }
}

const PROOF = [{ quote: 'We use Orion', document: '20-F', date: '2020-10-23', url: 'https://x.test/f' }]

function stated(over: Partial<StatedFact> = {}): StatedFact {
  return {
    key: '7',
    type: 'needs',
    from: { id: 'object:c:ibex', label: 'IBEX', kind: 'company' },
    to: { id: 'object:c:sw', label: 'SolarWinds', kind: 'company' },
    proof: PROOF,
    checked: 'Two readers',
    dataset: 'Reports',
    ...over,
  }
}

const facts = vi.mocked(fetchFacts)
const reports = vi.mocked(fetchStatedFacts)
const decision = vi.mocked(decideFact)

async function open(id?: string) {
  const view = mount(FactsView)
  await flushPromises()
  if (id) await view.get(`[data-testid="fact-open-${id}"]`).trigger('click')
  return view
}

describe('FactsView (RFC-150 §6)', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    setActivePinia(createPinia())
    facts.mockResolvedValue({ total: 1, facts: [fact(1)] })
    reports.mockResolvedValue({ total: 1, facts: [stated()] })
    vi.mocked(fetchKnowledgeTypes).mockResolvedValue({ kinds: [], links: [] })
    vi.mocked(fetchKnowledgeDatasets).mockResolvedValue({ datasets: [] })
    decision.mockImplementation(async (id, decided) => ({ id, decided, reviewer: decided && 'me' }))
  })

  it('is a list of short lines from everywhere, with nothing to judge in sight', async () => {
    const view = await open()
    expect(facts).toHaveBeenCalledWith({ state: 'shown', q: '', limit: 50, offset: 0 })
    expect(view.get('[data-testid="stated-7"]').text()).toContain('SolarWinds')
    expect(view.get('[data-testid="fact-1"]').text()).toContain('The Show')
    expect(view.text()).not.toContain('Wrong')
    expect(view.find('blockquote').exists()).toBe(false)
  })

  it('opens a fact on its words, who said them and when', async () => {
    const text = (await open('1')).get('[data-testid="fact-1"]').text()
    expect(text).toMatch(/It is dry\.\s+The mill needs the river\s*, said Ann\./)
    expect(text).toContain('Ann, Bob · Mills · 2026-01-02 · 1:02:05')
  })

  it.each([
    ['past', 'used or needed'],
    ['ended', 'no longer uses or needs'],
  ] as const)('says a need that is %s in its own words', async (held, verb) => {
    facts.mockResolvedValue({ total: 1, facts: [fact(1, { held })] })
    expect((await open()).get('[data-testid="fact-1"]').text()).toContain(verb)
  })

  it('shows a report\'s words with a link to it, and only a web address as a link', async () => {
    const bad = stated({ key: '8', proof: [{ ...PROOF[0], url: 'javascript:alert(1)' }] })
    reports.mockResolvedValue({ total: 2, facts: [stated(), bad] })
    const view = await open()
    await view.get('[data-testid="stated-7"] button').trigger('click')
    expect(view.get('[data-testid="stated-7"] a').attributes('href')).toBe('https://x.test/f')
    await view.get('[data-testid="stated-8"] button').trigger('click')
    expect(view.find('[data-testid="stated-8"] a').exists()).toBe(false)
  })

  it('opens the connections of a report\'s fact on the graph', async () => {
    const view = await open()
    const follow = vi.spyOn(useKnowledgeStore(), 'follow').mockResolvedValueOnce(false)
    await view.get('[data-testid="stated-7"] button').trigger('click')
    const see = view.get('[data-testid="stated-connections-7"]')
    await see.trigger('click')
    await flushPromises()
    expect(view.emitted('go-graph')).toBeUndefined()
    expect(view.find('[role="alert"]').exists()).toBe(true)
    follow.mockResolvedValueOnce(true)
    await see.trigger('click')
    await flushPromises()
    expect(view.emitted('go-graph')).toEqual([['object:c:ibex']])
  })

  it('keeps a judged fact on screen, and takes the word back', async () => {
    const view = await open('1')
    await view.get('[data-testid="fact-wrong-1"]').trigger('click')
    await flushPromises()
    expect(decision).toHaveBeenLastCalledWith(1, 'wrong')
    expect(view.get('[data-testid="fact-said-1"]').text()).toBe('Marked wrong')
    expect(view.get('[data-testid="facts-talk"] h3').text()).toContain('(0)')
    await view.get('[data-testid="fact-undo-1"]').trigger('click')
    await flushPromises()
    expect(decision).toHaveBeenLastCalledWith(1, null)
    expect(view.find('[data-testid="fact-right-1"]').exists()).toBe(true)
  })

  it('says so when a word was not saved, and does not show it as kept', async () => {
    decision.mockRejectedValue(new Error('no database'))
    const view = await open('1')
    await view.get('[data-testid="fact-right-1"]').trigger('click')
    await flushPromises()
    expect(view.get('[data-testid="facts-error"]').text()).toBe('Not saved: no database')
    expect(view.find('[data-testid="fact-said-1"]').exists()).toBe(false)
  })

  it('narrows to what a person has not checked, which only talk has', async () => {
    const view = await open()
    reports.mockClear()
    await view.get('[data-testid="facts-checked"]').setValue('new')
    await flushPromises()
    expect(facts).toHaveBeenLastCalledWith({ state: 'new', q: '', limit: 50, offset: 0 })
    expect(reports).not.toHaveBeenCalled()
    expect(view.find('[data-testid="facts-reports"]').exists()).toBe(false)
  })

  it('narrows to reports', async () => {
    const view = await open()
    facts.mockClear()
    await view.get('[data-testid="facts-from"]').setValue('reports')
    await flushPromises()
    expect(facts).not.toHaveBeenCalled()
    expect(view.find('[data-testid="facts-talk"]').exists()).toBe(false)
  })

  it('loads the rest without skipping what a decision moved', async () => {
    facts.mockResolvedValueOnce({ total: 3, facts: [fact(1), fact(2)] })
    const view = await open('1')
    await view.get('[data-testid="fact-wrong-1"]').trigger('click')
    await flushPromises()
    facts.mockResolvedValueOnce({ total: 2, facts: [fact(3)] })
    await view.get('[data-testid="facts-more"]').trigger('click')
    await flushPromises()
    expect(facts).toHaveBeenLastCalledWith({ state: 'shown', q: '', limit: 50, offset: 1 })
    expect(view.findAll('[data-testid="facts-talk"] li')).toHaveLength(3)
    expect(view.find('[data-testid="facts-more"]').exists()).toBe(false)
  })

  it('drops the answer of a list that was left', async () => {
    let late: (v: { total: number; facts: Fact[] }) => void = () => {}
    facts.mockReturnValueOnce(new Promise((done) => (late = done)))
    reports.mockResolvedValue({ total: 0, facts: [] })
    const view = mount(FactsView)
    facts.mockResolvedValueOnce({ total: 0, facts: [] })
    await view.get('[data-testid="facts-checked"]').setValue('wrong')
    late({ total: 1, facts: [fact(9)] })
    await flushPromises()
    expect(view.find('[data-testid="fact-9"]').exists()).toBe(false)
    expect(view.find('[data-testid="facts-empty"]').exists()).toBe(true)
  })

  it('searches both by a name, and shows what went wrong', async () => {
    const view = await open()
    facts.mockRejectedValueOnce(new Error('HTTP 500'))
    await view.get('[data-testid="facts-search"]').setValue('river')
    await view.get('form').trigger('submit')
    await flushPromises()
    expect(facts).toHaveBeenLastCalledWith({ state: 'shown', q: 'river', limit: 50, offset: 0 })
    expect(reports).toHaveBeenLastCalledWith('river', 50, 0)
    expect(view.get('[role="alert"]').text()).toBe('HTTP 500')
  })
})

describe('following proven links', () => {
  it('goes from an event to what it strikes and to those who need it by another name', async () => {
    setActivePinia(createPinia())
    const link = (from: string, type: string, to: string) => ({ type, from, to, props: {}, sources: [] })
    const all = [
      link('rule', 'limits', 'semiconductors'),
      link('old rule', 'limits', 'semiconductors'),
      link('semiconductors', 'same_name', 'chips'),
      link('ford', 'needs', 'chips'),
    ]
    const node = (id: string) => ({ id, kind: 'k', label: id, retired: false, props: {}, sources: [] })
    const read = vi.mocked(fetchKnowledgeThing).mockImplementation(async (id) => {
      const edges = all.filter((e) => e.from === id || e.to === id)
      const ids = new Set([id, ...edges.flatMap((e) => [e.from, e.to])])
      return { id, nodes: [...ids].map(node), edges, left: [] }
    })
    const store = useKnowledgeStore()
    const limits = { name: 'limits', label: '', inverse_label: '', definition: '', is_not: '' }
    store.linkTypes = { limits: { ...limits, strikes: true } }
    expect(await store.follow('rule')).toBe(true)
    expect(read.mock.calls.map(([id]) => id)).toEqual(['rule', 'semiconductors', 'chips'])
    expect(store.has('ford')).toBe(true)
  })

  beforeEach(() => vi.mocked(fetchKnowledgeThing).mockReset())

  it('goes from a company to the attack, and not to others that need the same', async () => {
    setActivePinia(createPinia())
    const link = (a: string, type: string, b: string, proven = true) => ({
      type,
      from: a,
      to: b,
      props: proven ? { proof: PROOF } : {},
      sources: [],
    })
    const all = [
      link('ibex', 'needs', 'sw'),
      link('other', 'needs', 'sw'),
      link('sw', 'makes', 'orion'),
      link('attack', 'went_through', 'orion'),
      link('attack', 'uses', 'malware', false),
    ]
    const node = (id: string) => ({ id, kind: 'k', label: id, retired: false, props: {}, sources: [] })
    const read = vi.mocked(fetchKnowledgeThing).mockImplementation(async (id) => {
      const edges = all.filter((e) => e.from === id || e.to === id)
      const ids = new Set([id, ...edges.flatMap((e) => [e.from, e.to])])
      return { id, nodes: [...ids].map(node), edges, left: [] }
    })
    const store = useKnowledgeStore()
    expect(await store.follow('ibex')).toBe(true)
    expect(read.mock.calls.map(([id]) => id)).toEqual(['ibex', 'sw', 'orion', 'attack'])
    expect(store.has('malware')).toBe(true)
    expect(store.focusId).toBe('ibex')
  })
})
