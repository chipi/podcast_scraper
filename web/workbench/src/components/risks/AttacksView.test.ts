// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import AttacksView from './AttacksView.vue'
import RisksView from './RisksView.vue'
import {
  decideName,
  fetchAttack,
  fetchAttacks,
  type Attack,
  type AtRisk,
  type AttackRow,
} from '../../api/attacksApi'
import { fetchKnowledgeDatasets, fetchKnowledgeTypes } from '../../api/knowledgeApi'
import { useKnowledgeStore } from '../../stores/knowledge'

vi.mock('../../api/attacksApi', () => ({
  fetchAttacks: vi.fn(),
  fetchAttack: vi.fn(),
  decideName: vi.fn(),
}))
vi.mock('../../api/knowledgeApi', () => ({
  fetchKnowledgeDatasets: vi.fn(),
  fetchKnowledgeThing: vi.fn(),
  fetchKnowledgeTypes: vi.fn(),
}))
vi.mock('../facts/FactsView.vue', () => ({ default: { template: '<p data-testid="facts" />' } }))

const row = (id: string, over: Partial<AttackRow> = {}): AttackRow => ({
  id,
  label: `Attack ${id}`,
  kind: 'security.campaign',
  number: 'C1',
  known_on: '2020-12',
  struck: ['Orion'],
  at_risk: 1,
  maybe: 0,
  unclear: 2,
  ...over,
})
const risk = (who: string, over: Partial<AtRisk> = {}): AtRisk => ({
  who,
  who_id: null,
  named: 'Orion',
  name_key: 'orion',
  target: 'thing:1',
  level: 'product',
  sure: true,
  decided: null,
  struck: 'Sun Orion',
  words: [{ quote: `${who} runs on it`, document: '10-K', date: '2020-10-23', url: 'https://x.test' }],
  impact: '',
  ...over,
})
const detail = (id: string, over: Partial<Attack> = {}): Attack => ({
  id,
  label: `Attack ${id}`,
  kind: 'security.campaign',
  props: {
    description: 'It happened.',
    action: 'Update it.',
    steps: ['First this', 'Then that'],
    likely_to_be_attacked: 'raised',
  },
  sources: [],
  known_on: '2020-12',
  struck: [{ label: 'Sun Orion', proof: [] }],
  at_risk: [
    risk('Ann', { impact: 'we would stop' }),
    risk('Bob', { level: 'maker' }),
    risk('Dan', { level: 'kind' }),
    risk('Cat', { sure: false, level: 'maker', named: 'Sun devices', target: 'maker:sun' }),
  ],
  by: ['Gang'],
  used: [
    { kind: 'Malware', names: ['Worm'] },
    { kind: 'Techniques', names: Array.from({ length: 10 }, (_, i) => `Way ${i}`) },
  ],
  measures: [{ label: 'Train people', against: 3 }],
  ...over,
})

const list = vi.mocked(fetchAttacks)
const one = vi.mocked(fetchAttack)

async function open() {
  const view = mount(AttacksView)
  await flushPromises()
  return view
}

describe('AttacksView (RFC-151)', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    setActivePinia(createPinia())
    list.mockResolvedValue({ total: 2, attacks: [row('a'), row('b')] })
    vi.mocked(fetchKnowledgeTypes).mockResolvedValue({ kinds: [], links: [] })
    vi.mocked(fetchKnowledgeDatasets).mockResolvedValue({ datasets: [] })
    one.mockImplementation(async (id) => detail(id))
    vi.mocked(decideName).mockResolvedValue({ decided: 'same' })
  })

  it('opens on the latest attack that touches someone', async () => {
    const view = await open()
    expect(list).toHaveBeenCalledWith({ q: '', touching: true, limit: 50, offset: 0 })
    expect(one).toHaveBeenCalledWith('a')
    expect(view.get('[data-testid="attack-a"]').text()).toContain('1 at risk, 2 not clear')
    expect(view.get('header').text()).toContain('done by Gang')
  })

  it('says who is at risk, how sure that is, and what they say it would do', async () => {
    const view = await open()
    const by = (id: string) => view.get(`[data-testid="risk-${id}"]`).text()
    expect(by('product')).toContain('Ann')
    expect(by('product')).toContain('“we would stop”')
    expect(by('product')).toContain('written 2 months before it became known')
    expect(by('maker')).toContain('Bob')
    expect(by('kind')).toContain('Dan')
    expect(by('unclear')).toContain('Is “Sun devices” the same as Sun Orion')
    expect(view.text()).toContain('does not say that anyone here was hit')
  })

  it('says what to do and how it was done', async () => {
    const text = (await open()).get('[data-testid="attack-detail"]').text()
    for (const part of ['First this', 'a month: raised', 'Update it.', 'Train people', 'helps against 3', 'Malware: Worm', 'Techniques:', 'and 2 more'])
      expect(text).toContain(part)
  })

  it('does not take no words for no risk', async () => {
    one.mockResolvedValue(detail('a', { at_risk: [] }))
    expect((await open()).get('[data-testid="attack-nobody"]').text()).toContain('does not mean')
  })

  it('keeps an answer on a name and reads again', async () => {
    const view = await open()
    await view.get('[data-testid="name-same"]').trigger('click')
    await flushPromises()
    expect(decideName).toHaveBeenCalledWith('Sun devices', 'maker:sun', 'same')
    expect(one).toHaveBeenCalledTimes(2)
    expect(list).toHaveBeenCalledTimes(2)
  })

  it('says so when an answer was not saved', async () => {
    vi.mocked(decideName).mockRejectedValue(new Error('no database'))
    const view = await open()
    await view.get('[data-testid="name-different"]').trigger('click')
    await flushPromises()
    expect(view.get('[role="alert"]').text()).toBe('Not saved: no database')
  })

  it('shows the attack chosen last, whatever comes in first', async () => {
    let late: (v: Attack) => void = () => {}
    one.mockReturnValueOnce(new Promise((done) => (late = done)))
    const view = await open()
    await view.get('[data-testid="attack-b"]').trigger('click')
    late(detail('a'))
    await flushPromises()
    expect(view.get('h2').text()).toBe('Attack b')
  })

  it('goes to the graph from the attack', async () => {
    const view = await open()
    vi.spyOn(useKnowledgeStore(), 'hydrate').mockResolvedValue()
    vi.spyOn(useKnowledgeStore(), 'follow').mockResolvedValue(true)
    await view.get('[data-testid="attack-connections"]').trigger('click')
    await flushPromises()
    expect(view.emitted('go-graph')).toEqual([['a']])
  })

  it('leaves nothing on screen when nothing is found', async () => {
    const view = await open()
    list.mockResolvedValue({ total: 0, attacks: [] })
    await view.get('[data-testid="attacks-touching"]').setValue(false)
    await flushPromises()
    expect(list).toHaveBeenLastCalledWith({ q: '', touching: false, limit: 50, offset: 0 })
    expect(view.find('[data-testid="attack-detail"]').exists()).toBe(false)
  })

  it('is the first of the two views, with the facts behind it', async () => {
    const view = mount(RisksView)
    await flushPromises()
    expect(view.find('[data-testid="attacks-view"]').exists()).toBe(true)
    expect(view.find('[data-testid="facts"]').exists()).toBe(false)
    await view.get('[data-testid="risks-facts"]').trigger('click')
    expect(view.find('[data-testid="facts"]').exists()).toBe(true)
  })
})
