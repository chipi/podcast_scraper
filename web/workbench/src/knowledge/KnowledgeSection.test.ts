// @vitest-environment happy-dom
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it } from 'vitest'

import type { NodeDetailContext } from '../extensions'
import { learnKinds } from './kinds'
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
          property('file', 'File', 'link'),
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
        properties: [
          property('products', 'Product named', 'list'),
          property('references', 'Reports that say so', 'links'),
          property('description', 'Description'),
          property('versions', 'Versions stated', 'ranges'),
          property('listed', 'Versions listed', 'list'),
        ],
      },
      'security.uses': {
        name: 'security.uses',
        label: 'uses',
        inverse_label: 'is used by',
        definition: '',
        is_not: '',
        properties: [property('description', 'Description'), property('listed', 'Versions listed', 'list')],
      },
    }
    store.nodes = new Map([
      [
        'g',
        {
          id: 'g',
          entity_type: 'security.group',
          label: 'Spider',
          retired: false,
          props: {
            aliases: ['Gold Melody'],
            number: 'G1',
            description: 'A crew.',
            secret: 'not declared',
            file: 'https://a.test/x.pdf',
          },
          sources: [source],
          same: [
            {
              id: 'm',
              label: 'Spider',
              entity_type: 'security.group',
              props: { role: 'initial access broker', aliases: ['Gold Melody'], file: 'https://b.test/y.pdf' },
              datasets: ['Matrix'],
              why: [
                { with: 'g', rule: 'name', basis: 'spider' },
                { with: 'g', rule: 'checked', basis: 'read' },
                { with: 'g', rule: 'declared', basis: 'a module' },
                { with: 'g', rule: 'number', basis: 'mitre-attack:G1' },
              ],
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
          props: { products: ['Log4j'], references: ['https://www.cisa.gov/a'], odd: 1, description: 'Through its web shell.' },
          sources: [source],
        },
      ],
      // A relationship that says nothing more than that it holds is not listed again.
      ['b', { type: 'security.uses', from: 'g', to: 't', props: { listed: ['1.0', '1.1'] }, sources: [source] }],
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
    // What its source says of how: the description of the relationship itself.
    expect(said.text()).toContain('Through its web shell.')
    // What a statement says of versions is told whole on a finding, not in part here; and a
    // relationship that says nothing more than that it holds is not listed again.
    expect(said.text()).not.toContain('Versions listed')
    expect(said.text()).not.toContain('Other')
  })

  it('says whose picture the icon is, when its module says so', () => {
    expect(open().find('[data-testid="knowledge-icon-credit"]').exists()).toBe(false)
    learnKinds([
      {
        name: 'security.group',
        label: 'Threat group',
        look: {
          colour: '#8c2f5b',
          border: '#591a38',
          shape: 'ellipse',
          size: 38,
          icon: { form: 'whole', media: 'image/png', sha: 'x', credit: 'STIX icons by Bret Jordan, CC BY-SA 4.0' },
        },
      },
    ])
    expect(open().get('[data-testid="knowledge-icon-credit"]').text()).toBe(
      'Icon: STIX icons by Bret Jordan, CC BY-SA 4.0.',
    )
    learnKinds([])
  })

  it('shows what each joined catalogue says more than the first', () => {
    const same = open().get('[data-testid="knowledge-same"]').text()
    // Each rule that joined them is said in words: a name, a model that read both, the module, a number.
    expect(same).toContain(
      'Joined by the same name; a language model read both and called them one; its module knows them to be one; the same number, mitre-attack:G1.',
    )
    expect(same).toContain('Role')
    expect(same).toContain('initial access broker')
    // Another catalogue's file is another file, though both are shown by a link alone.
    expect(open().get('[data-testid="knowledge-same"] a').attributes('href')).toBe('https://b.test/y.pdf')
    // What the entity above already says is not said again.
    expect(same).not.toContain('Also called')
  })
})
