// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import FactsView from './FactsView.vue'
import { decideFact, fetchFacts, type Fact } from '../../api/factsApi'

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

const facts = vi.mocked(fetchFacts)
const decision = vi.mocked(decideFact)

async function open() {
  const view = mount(FactsView)
  await flushPromises()
  return view
}

describe('FactsView (RFC-150 §6)', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    facts.mockResolvedValue({ total: 1, facts: [fact(1)] })
    decision.mockImplementation(async (id, decided) => ({ id, decided, reviewer: decided && 'me' }))
  })

  it('opens on what nobody has judged, with the words, who said them and when', async () => {
    const view = await open()
    expect(facts).toHaveBeenCalledWith({ state: 'new', q: '', limit: 50, offset: 0 })
    const text = view.get('[data-testid="fact-1"]').text()
    for (const part of ['The mill needs the river', 'Ann, Bob', 'The Show · Mills · 2026-01-02 · 1:02:05'])
      expect(text).toContain(part)
    expect(text).toMatch(/It is dry\.\s+The mill needs the river\s*, said Ann\./)
    expect(view.get('[data-testid="fact-quote-1"]').text()).toBe('The mill needs the river')
    expect(view.get('[data-testid="facts-count"]').text()).toContain('1 fact.')
  })

  it.each([
    ['past', 'used or needed'],
    ['ended', 'no longer uses or needs'],
  ] as const)('says a need that is %s in its own words', async (held, verb) => {
    facts.mockResolvedValue({ total: 1, facts: [fact(1, { held })] })
    expect((await open()).get('[data-testid="fact-1"] p').text()).toContain(verb)
  })

  it('keeps a judged fact on screen, and takes the word back', async () => {
    const view = await open()
    await view.get('[data-testid="fact-wrong-1"]').trigger('click')
    await flushPromises()
    expect(decision).toHaveBeenLastCalledWith(1, 'wrong')
    expect(view.get('[data-testid="fact-said-1"]').text()).toBe('Marked wrong')
    expect(view.get('[data-testid="facts-count"]').text()).toContain('0 facts.')
    await view.get('[data-testid="fact-undo-1"]').trigger('click')
    await flushPromises()
    expect(decision).toHaveBeenLastCalledWith(1, null)
    expect(view.find('[data-testid="fact-right-1"]').exists()).toBe(true)
    expect(view.get('[data-testid="facts-count"]').text()).toContain('1 fact.')
  })

  it('says so when a word was not saved, and does not show it as kept', async () => {
    decision.mockRejectedValue(new Error('no database'))
    const view = await open()
    await view.get('[data-testid="fact-right-1"]').trigger('click')
    await flushPromises()
    expect(view.get('[data-testid="facts-error"]').text()).toBe('Not saved: no database')
    expect(view.find('[data-testid="fact-said-1"]').exists()).toBe(false)
  })

  it('loads the rest without skipping what a decision moved', async () => {
    facts.mockResolvedValueOnce({ total: 3, facts: [fact(1), fact(2)] })
    const view = await open()
    await view.get('[data-testid="fact-right-1"]').trigger('click')
    await flushPromises()
    facts.mockResolvedValueOnce({ total: 2, facts: [fact(3)] })
    await view.get('[data-testid="facts-more"]').trigger('click')
    await flushPromises()
    expect(facts).toHaveBeenLastCalledWith({ state: 'new', q: '', limit: 50, offset: 1 })
    expect(view.findAll('li')).toHaveLength(3)
    expect(view.find('[data-testid="facts-more"]').exists()).toBe(false)
  })

  it('drops the answer of a list that was left', async () => {
    let late: (v: { total: number; facts: Fact[] }) => void = () => {}
    facts.mockReturnValueOnce(new Promise((done) => (late = done)))
    const view = mount(FactsView)
    facts.mockResolvedValueOnce({ total: 0, facts: [] })
    await view.get('[data-testid="facts-state-wrong"]').trigger('click')
    late({ total: 1, facts: [fact(9)] })
    await flushPromises()
    expect(view.find('[data-testid="fact-9"]').exists()).toBe(false)
    expect(view.find('[data-testid="facts-empty"]').exists()).toBe(true)
  })

  it('searches by a name, and shows what went wrong', async () => {
    const view = await open()
    facts.mockRejectedValueOnce(new Error('HTTP 500'))
    await view.get('[data-testid="facts-search"]').setValue('river')
    await view.get('form').trigger('submit')
    await flushPromises()
    expect(facts).toHaveBeenLastCalledWith({ state: 'new', q: 'river', limit: 50, offset: 0 })
    expect(view.get('[role="alert"]').text()).toBe('HTTP 500')
  })
})
