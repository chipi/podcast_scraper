// @vitest-environment happy-dom
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it } from 'vitest'

import type { NodeDetailContext } from '../extensions'
import { useKnowledgeStore } from '../stores/knowledge'
import KnowledgeSection from './KnowledgeSection.vue'

const source = {
  origin: 'curator',
  dataset: 'Catalogue',
  url: null,
  version: 'v1',
  released_at: null,
  licence: null,
  licence_url: null,
  credit: null,
}
const property = (name: string, label: string, kind = 'text') => ({ name, label, kind, definition: '' })

describe('the details of a catalogued entity are shown by what its type declares', () => {
  beforeEach(() => setActivePinia(createPinia()))

  function open() {
    const store = useKnowledgeStore()
    store.kinds = {
      'security.group': {
        name: 'security.group',
        label: 'Threat group',
        plural: 'Threat groups',
        definition: 'People who attack together.',
        is_not: '',
        properties: [
          property('role', 'Role'),
          property('aliases', 'Also called', 'list'),
          property('number', 'Number'),
          property('description', 'Description'),
        ],
      },
      'security.weakness': { name: 'security.weakness', label: 'Weakness', plural: 'Weaknesses', definition: '', is_not: '' },
    }
    store.linkTypes = {
      'security.exploits': {
        name: 'security.exploits',
        label: 'exploits',
        inverse_label: 'is exploited by',
        definition: '',
        is_not: '',
        properties: [property('products', 'Product named', 'list'), property('references', 'Reports that say so', 'links')],
      },
      'security.uses': { name: 'security.uses', label: 'uses', inverse_label: 'is used by', definition: '', is_not: '' },
    }
    store.nodes = new Map([
      [
        'g',
        {
          id: 'g',
          entity_type: 'security.group',
          label: 'Spider',
          retired: false,
          props: { aliases: ['Gold Melody'], number: 'G1', description: 'A crew.', secret: 'not declared' },
          sources: [source],
          same: [
            {
              id: 'm',
              label: 'Spider',
              entity_type: 'security.group',
              props: { role: 'initial access broker', aliases: ['Gold Melody'] },
              datasets: ['Matrix'],
              why: [{ with: 'g', rule: 'name', basis: 'spider' }],
            },
          ],
        },
      ],
      ['w', { id: 'w', entity_type: 'security.weakness', label: 'Fault', retired: false, props: {}, sources: [source] }],
      ['t', { id: 't', entity_type: 'security.weakness', label: 'Other', retired: false, props: {}, sources: [source] }],
    ])
    store.edges = new Map([
      [
        'a',
        {
          type: 'security.exploits',
          from: 'g',
          to: 'w',
          props: { products: ['Log4j'], references: ['https://www.cisa.gov/a'], odd: 1 },
          sources: [source],
        },
      ],
      // A relationship that says nothing more than that it holds is not listed again.
      ['b', { type: 'security.uses', from: 'g', to: 't', props: {}, sources: [source] }],
    ])
    return mount(KnowledgeSection, { props: { ctx: { nodeId: 'g' } as NodeDetailContext } })
  }

  it('shows the declared properties, and nothing that no type declares', () => {
    const text = open().get('[data-testid="knowledge-properties"]').text()
    expect(text).toContain('Also called')
    expect(text).toContain('Gold Melody')
    // The number and the description stand above; an undeclared property is not shown.
    expect(text).not.toContain('G1')
    expect(text).not.toContain('not declared')
  })

  it('says what its sources say of a relationship, in the type’s words', () => {
    const said = open().get('[data-testid="knowledge-said"]')
    expect(said.text()).toContain('exploits Fault')
    expect(said.text()).toContain('Product named')
    expect(said.text()).toContain('Log4j')
    expect(said.get('a').attributes('href')).toBe('https://www.cisa.gov/a')
    expect(said.text()).not.toContain('Other')
  })

  it('shows what each joined catalogue says more than the first', () => {
    const same = open().get('[data-testid="knowledge-same"]').text()
    expect(same).toContain('Role')
    expect(same).toContain('initial access broker')
    // What the entity above already says is not said again.
    expect(same).not.toContain('Also called')
  })
})
