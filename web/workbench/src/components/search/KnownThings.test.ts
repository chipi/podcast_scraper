// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import KnownThings from './KnownThings.vue'
import {
  fetchKnowledgeDatasets,
  fetchKnowledgeTypes,
  findKnowledge,
  type KnowledgeFound,
} from '../../api/knowledgeApi'
import { useKnowledgeStore } from '../../stores/knowledge'
import { useSearchStore } from '../../stores/search'

vi.mock('../../api/knowledgeApi', () => ({
  findKnowledge: vi.fn(),
  fetchKnowledgeDatasets: vi.fn(),
  fetchKnowledgeThing: vi.fn(),
  fetchKnowledgeTypes: vi.fn(),
}))

const thing = (label: string): KnowledgeFound => ({
  id: `object:t:${label}`,
  entity_type: 'country',
  label,
  number: null,
  retired: false,
  datasets: ['USGS'],
})
const find = vi.mocked(findKnowledge)

async function type(text: string) {
  useSearchStore().query = text
  await vi.advanceTimersByTimeAsync(300)
  await flushPromises()
}

describe('KnownThings', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.resetAllMocks()
    setActivePinia(createPinia())
    vi.mocked(fetchKnowledgeTypes).mockResolvedValue({ entity_types: [], relationship_types: [] })
    vi.mocked(fetchKnowledgeDatasets).mockResolvedValue({ datasets: [] })
    find.mockResolvedValue({ entities: [thing('Japan')] })
  })
  afterEach(() => vi.useRealTimers())

  it('shows what is known by a name, and opens it', async () => {
    const view = mount(KnownThings)
    expect(view.find('[data-testid="known-things"]').exists()).toBe(false)
    await type('japan')
    expect(find).toHaveBeenCalledWith('japan', 8)
    const open = vi.spyOn(useKnowledgeStore(), 'open').mockResolvedValueOnce(false)
    await view.get('[data-testid="known-object:t:Japan"]').trigger('click')
    await flushPromises()
    expect(view.emitted('open-known')).toBeUndefined()
    expect(view.find('[role="alert"]').exists()).toBe(true)
    open.mockResolvedValueOnce(true)
    await view.get('[data-testid="known-object:t:Japan"]').trigger('click')
    await flushPromises()
    expect(view.emitted('open-known')).toEqual([['object:t:Japan']])
  })

  it('shows nothing, and does not break, when the server answers without a list', async () => {
    // A server without reference data, or a mocked one, may answer `{}`.
    find.mockResolvedValueOnce({} as never)
    const view = mount(KnownThings)
    await type('japan')
    expect(view.find('[data-testid="known-things"]').exists()).toBe(false)
  })

  it('says so when it only guesses', async () => {
    find.mockResolvedValueOnce({ entities: [{ ...thing('Kimsuky'), guess: true }] })
    const view = mount(KnownThings)
    await type('kimsuki')
    expect(view.get('h3').text()).toMatch(/Did you mean/)
  })

  it('does not ask for a sentence or for two letters', async () => {
    mount(KnownThings)
    await type('ja')
    await type('what did they say about the war in japan')
    expect(find).not.toHaveBeenCalled()
  })

  it('shows the answer to the last name only, and nothing when it fails', async () => {
    const view = mount(KnownThings)
    let late: (v: { entities: KnowledgeFound[] }) => void = () => {}
    find.mockReturnValueOnce(new Promise((done) => (late = done)))
    await type('jap')
    await type('japan')
    late({ entities: [thing('Late')] })
    await flushPromises()
    expect(view.text()).toContain('Japan')
    expect(view.text()).not.toContain('Late')
    find.mockRejectedValueOnce(new Error('404'))
    await type('china')
    expect(view.find('[data-testid="known-things"]').exists()).toBe(false)
  })
})
