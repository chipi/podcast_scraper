// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  fetchKnowledgeTypes: vi.fn(),
  fetchKnowledgeDatasets: vi.fn(),
  fetchKnowledgeThing: vi.fn(),
  findKnowledge: vi.fn(),
}))
vi.mock('../api/knowledgeApi', () => api)

import { useKnowledgeStore } from '../stores/knowledge'
import KnowledgePanel from './KnowledgePanel.vue'

const node = (id: string, label: string) => ({
  id,
  entity_type: 'security.group',
  label,
  retired: false,
  props: {},
  sources: [],
})
const type = (name: string, label: string) => ({ name, label, plural: label, definition: '', is_not: '' })

async function open() {
  const view = mount(KnowledgePanel)
  await flushPromises()
  return view
}

async function ask(view: Awaited<ReturnType<typeof open>>, text: string) {
  await view.get('[data-testid="knowledge-search"]').setValue(text)
  await vi.advanceTimersByTimeAsync(250)
  await flushPromises()
}

describe('KnowledgePanel', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.clearAllMocks()
    setActivePinia(createPinia())
    api.fetchKnowledgeTypes.mockResolvedValue({
      entity_types: [type('security.malware', 'Malware'), type('security.group', 'Threat group')],
      relationship_types: [],
    })
    api.fetchKnowledgeDatasets.mockResolvedValue({ datasets: [{ show: 'yes' }] })
    api.findKnowledge.mockResolvedValue({ entities: [] })
  })
  afterEach(() => vi.useRealTimers())

  it('looks for any type, or only for the one chosen', async () => {
    const view = await open()
    const options = view.get('[data-testid="knowledge-type"]').findAll('option')
    expect(options.map((o) => o.text())).toEqual(['Any type', 'Malware', 'Threat group'])
    await ask(view, 'apt29')
    expect(api.findKnowledge).toHaveBeenLastCalledWith('apt29', 12, '')
    expect(view.text()).toContain('Nothing in the reference data is called “apt29”.')
    // Choosing a type asks again, for that type alone.
    await view.get('[data-testid="knowledge-type"]').setValue('security.group')
    await vi.advanceTimersByTimeAsync(250)
    await flushPromises()
    expect(api.findKnowledge).toHaveBeenLastCalledWith('apt29', 12, 'security.group')
    expect(view.text()).toContain('called “apt29”, of this type.')
  })

  it('says what a solid and a dashed line mean, the dashed only when one is drawn', async () => {
    const found = { ...node('object:a', 'APT29'), number: null, datasets: ['Catalogue'] }
    api.findKnowledge.mockResolvedValue({ entities: [found] })
    api.fetchKnowledgeThing.mockResolvedValue({
      id: 'object:a',
      nodes: [node('object:a', 'APT29'), node('object:b', 'Worm')],
      edges: [{ type: 'security.uses', from: 'object:a', to: 'object:b', props: {}, sources: [] }],
      left: [],
    })
    const view = await open()
    await ask(view, 'apt29')
    await view.get('[role="option"]').trigger('click')
    await flushPromises()
    const key = () => view.get('[data-testid="knowledge-key"]').text()
    expect(key()).toBe('Solid line: a catalogue states it.')
    api.fetchKnowledgeThing.mockResolvedValue({
      id: 'object:a',
      nodes: [node('object:a', 'APT29'), node('object:c', 'Apt 29')],
      edges: [{ type: 'same_name', from: 'object:a', to: 'object:c', props: {}, sources: [] }],
      left: [],
    })
    await ask(view, 'apt29')
    await view.get('[role="option"]').trigger('click')
    await flushPromises()
    expect(key()).toContain('Dashed line: possibly the same entity, by name or number; nobody states it.')
    expect(key()).not.toContain('Dotted line')
    // What a rule derived comes with the entity from the graph, and the key says what it is.
    const store = useKnowledgeStore()
    api.fetchKnowledgeThing.mockResolvedValue({
      id: 'object:a',
      nodes: [node('object:a', 'APT29'), node('object:c', 'Apt 29')],
      edges: [
        { type: 'potentially_affects', from: 'object:a', to: 'object:c', props: {}, sources: [], derived: true },
      ],
      left: [],
    })
    await store.open('object:a', { add: true, derived: 6 })
    await flushPromises()
    expect([...store.edges.values()].filter((e) => e.type === 'potentially_affects')).toHaveLength(1)
    expect(key()).toContain('Dotted line: derived by a rule from what catalogues state')
  })
})
