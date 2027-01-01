// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NodeDetailContext } from '../extensions'

const api = vi.hoisted(() => ({
  fetchKnowledgeTypes: vi.fn(),
  fetchKnowledgeDatasets: vi.fn(),
  fetchKnowledgeThing: vi.fn(),
  fetchKnowledgePossibly: vi.fn(),
}))
vi.mock('../api/knowledgeApi', () => api)

import KnowledgePossibly from './KnowledgePossibly.vue'

function ctx(nodeId: string, label: string): NodeDetailContext {
  return {
    nodeId,
    nodeType: 'Entity',
    node: { id: nodeId, type: 'Entity', properties: { label } },
    goGraph: vi.fn(),
  } as unknown as NodeDetailContext
}

describe('KnowledgePossibly', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    api.fetchKnowledgeTypes.mockResolvedValue({
      entity_types: [{ name: 'security.malware', label: 'Malware', plural: 'Malware' }],
      relationship_types: [],
    })
    api.fetchKnowledgeDatasets.mockResolvedValue({ datasets: [{ show: 'yes' }] })
  })

  it('offers the catalogued entity of the same name, as a suggestion', async () => {
    api.fetchKnowledgePossibly.mockResolvedValue({
      entities: [
        {
          id: 'object:stix:malware--1',
          entity_type: 'security.malware',
          label: 'Cobalt Strike',
          datasets: ['MITRE ATT&CK for enterprise', 'Malpedia'],
        },
      ],
    })
    const at = ctx('object:cobalt-strike', 'Cobalt Strike')
    const w = mount(KnowledgePossibly, { props: { ctx: at } })
    await flushPromises()
    expect(api.fetchKnowledgePossibly).toHaveBeenCalledWith('object:cobalt-strike')
    const said = w.get('[data-testid="knowledge-possibly"]').text()
    expect(said).toContain('Possibly the same')
    expect(said).toContain('Cobalt Strike (Malware)')
    expect(said).toContain('MITRE ATT&CK for enterprise, Malpedia')
    expect(said).toContain('Nothing joins the two')
    api.fetchKnowledgeThing.mockResolvedValue({
      id: 'object:stix:malware--1',
      nodes: [
        {
          id: 'object:stix:malware--1',
          entity_type: 'security.malware',
          label: 'Cobalt Strike',
          retired: false,
          props: {},
          sources: [],
        },
      ],
      edges: [],
      left: [],
    })
    await w.get('[data-testid="knowledge-possibly-open"]').trigger('click')
    await flushPromises()
    expect(api.fetchKnowledgeThing).toHaveBeenCalledWith('object:stix:malware--1', { derived: false })
    expect(at.goGraph).toHaveBeenCalled()
  })

  it.each([
    ['topic:ransomware', 'Ransomware'],
    ['object:stix:malware--1', 'Cobalt Strike'],
    ['person:ann:smith', 'Ann Smith'],
  ])('asks nothing for %s', async (id, label) => {
    const w = mount(KnowledgePossibly, { props: { ctx: ctx(id, label) } })
    await flushPromises()
    expect(api.fetchKnowledgePossibly).not.toHaveBeenCalled()
    expect(w.find('[data-testid="knowledge-possibly"]').exists()).toBe(false)
  })

  it('reads which datasets are loaded by itself, and asks nothing when none may be shown', async () => {
    api.fetchKnowledgePossibly.mockResolvedValue({ entities: [] })
    mount(KnowledgePossibly, { props: { ctx: ctx('org:acme', 'Acme') } })
    await flushPromises()
    // Nothing else had read the datasets: the section did, and then asked.
    expect(api.fetchKnowledgeDatasets).toHaveBeenCalledTimes(1)
    expect(api.fetchKnowledgePossibly).toHaveBeenCalledWith('org:acme')
    setActivePinia(createPinia())
    vi.clearAllMocks()
    api.fetchKnowledgeDatasets.mockResolvedValue({ datasets: [{ show: 'no' }] })
    mount(KnowledgePossibly, { props: { ctx: ctx('org:acme', 'Acme') } })
    await flushPromises()
    expect(api.fetchKnowledgePossibly).not.toHaveBeenCalled()
  })

  it('says nothing when no catalogue holds the name', async () => {
    api.fetchKnowledgePossibly.mockResolvedValue({ entities: [] })
    const w = mount(KnowledgePossibly, { props: { ctx: ctx('org:acme', 'Acme') } })
    await flushPromises()
    expect(api.fetchKnowledgePossibly).toHaveBeenCalledWith('org:acme')
    expect(w.find('[data-testid="knowledge-possibly"]').exists()).toBe(false)
  })
})
