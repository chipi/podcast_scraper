// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import FactsView from './FactsView.vue'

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

const PROOF = [{ quote: 'We use Orion', document: '20-F', date: '2020-10-23', url: 'https://x.test/f' }]

function stated(over: Partial<StatedFact> = {}): StatedFact {
  return {
    key: '7',
    type: 'needs',
    from: { id: 'object:c:ibex', label: 'IBEX', entity_type: 'company' },
    to: { id: 'object:c:sw', label: 'SolarWinds', entity_type: 'company' },
    proof: PROOF,
    checked: 'Two readers',
    dataset: 'Reports',
    ...over,
  }
}

const reports = vi.mocked(fetchStatedFacts)

async function open() {
  const view = mount(FactsView)
  await flushPromises()
  return view
}

describe('FactsView', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    setActivePinia(createPinia())
    reports.mockResolvedValue({ total: 1, facts: [stated()] })
    vi.mocked(fetchKnowledgeTypes).mockResolvedValue({ entity_types: [], relationship_types: [] })
    vi.mocked(fetchKnowledgeDatasets).mockResolvedValue({ datasets: [] })
  })

  it('lists what sources state, and offers nothing to judge and nothing from talk', async () => {
    const view = await open()
    expect(reports).toHaveBeenCalledWith('', 50, 0)
    expect(view.get('[data-testid="stated-7"]').text()).toContain('IBEX')
    expect(view.find('[data-testid="facts-from"]').exists()).toBe(false)
    expect(view.find('[data-testid="facts-checked"]').exists()).toBe(false)
    expect(view.find('[data-testid="facts-talk"]').exists()).toBe(false)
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

  it('loads the rest, and drops the answer of a search that was left', async () => {
    reports.mockResolvedValueOnce({ total: 2, facts: [stated()] })
    const view = await open()
    reports.mockResolvedValueOnce({ total: 2, facts: [stated({ key: '8' })] })
    await view.get('[data-testid="facts-more-reports"]').trigger('click')
    await flushPromises()
    expect(reports).toHaveBeenLastCalledWith('', 50, 1)
    expect(view.findAll('[data-testid^="stated-connections-"], [data-testid^="stated-"]').length).toBe(2)
    let late: (v: { total: number; facts: StatedFact[] }) => void = () => {}
    reports.mockReturnValueOnce(new Promise((done) => (late = done)))
    await view.get('form').trigger('submit')
    reports.mockResolvedValueOnce({ total: 0, facts: [] })
    await view.get('form').trigger('submit')
    late({ total: 1, facts: [stated({ key: '9' })] })
    await flushPromises()
    expect(view.find('[data-testid="stated-9"]').exists()).toBe(false)
    expect(view.find('[data-testid="facts-empty"]').exists()).toBe(true)
  })

  it('searches by a name, and shows what went wrong', async () => {
    const view = await open()
    reports.mockRejectedValueOnce(new Error('HTTP 500'))
    await view.get('[data-testid="facts-search"]').setValue(' river ')
    await view.get('form').trigger('submit')
    await flushPromises()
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
    const node = (id: string) => ({ id, entity_type: 'k', label: id, retired: false, props: {}, sources: [] })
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
    const node = (id: string) => ({ id, entity_type: 'k', label: id, retired: false, props: {}, sources: [] })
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
