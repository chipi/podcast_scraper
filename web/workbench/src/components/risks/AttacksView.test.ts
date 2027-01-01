// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import AttacksView from './AttacksView.vue'
import RisksView from './RisksView.vue'
import '../../modules/risks'
import '../../modules/assets'
import {
  fetchAttack,
  fetchAttacks,
  type Attack,
  type AtRisk,
  type AttackRow,
} from '../../api/attacksApi'
import { fetchFindings, type Finding, type Findings } from '../../api/assetsApi'
import { fetchKnowledgeDatasets, fetchKnowledgeThing, fetchKnowledgeTypes } from '../../api/knowledgeApi'
import { useKnowledgeStore } from '../../stores/knowledge'

vi.mock('../../api/attacksApi', () => ({
  fetchAttacks: vi.fn(),
  fetchAttack: vi.fn(),
}))
vi.mock('../../api/knowledgeApi', () => ({
  fetchKnowledgeDatasets: vi.fn(),
  fetchKnowledgeThing: vi.fn(),
  fetchKnowledgeTypes: vi.fn(),
}))
vi.mock('../../api/assetsApi', () => ({ fetchFindings: vi.fn() }))
vi.mock('../facts/FactsView.vue', () => ({ default: { template: '<p data-testid="facts" />' } }))
vi.mock('./AssetsView.vue', () => ({ default: { template: '<p data-testid="assets" />' } }))

/** A finding of one of my assets about the event ``subject``. */
const mine = (asset: number, subject: string, over: Partial<Finding> = {}): Finding => ({
  id: `${asset}|${subject}`,
  asset: { id: asset, name: 'Broker', version: `5.${asset}` },
  matched: { id: 'object:test:orion', label: 'Sun Orion', how: 'identifier' },
  subject: {
    id: subject,
    label: `Attack ${subject}`,
    entity_type: 'security.weakness',
    number: `N-${subject}`,
    known_on: '2024-01-01',
    known_as: 'listed on',
    action: '',
    url: null,
  },
  level: 'affected_by_version',
  fixed_in: ['5.19.4'],
  stated_versions: [],
  more_versions: 0,
  every_version: false,
  only_with: [],
  only_for: [],
  conditions_vary: false,
  truncated: false,
  distance_km: null,
  inside_outline: null,
  country_named: null,
  watch_km: null,
  worked_out: '',
  path: [],
  status: null,
  ...over,
})
const SOFTWARE = {
  kind: 'software' as const,
  cpe: '',
  purl: '',
  outline: null,
  note: '',
  country: '',
  lat: null,
  lon: null,
  matched: null,
  also_matched: [],
}
const held = (over: Partial<Findings> = {}): Findings => ({
  assets: [
    { ...SOFTWARE, id: 1, name: 'Broker', version: '5.1', not_watched: null },
    { ...SOFTWARE, id: 2, name: 'Broker', version: '5.2', not_watched: null },
    { ...SOFTWARE, id: 3, name: 'Ledger', version: '', not_watched: 'it has no identifier' },
  ],
  findings: [mine(1, 'a')],
  open: 1,
  outside: [{ asset: { id: 2, name: 'Broker', version: '6.2.3' }, subject_id: 'a' }],
  reached_by: [],
  not_affected_by_version: 1,
  over: 0,
  ...over,
})

const row = (id: string, over: Partial<AttackRow> = {}): AttackRow => ({
  id,
  label: `Attack ${id}`,
  entity_type: 'security.campaign',
  number: 'C1',
  known_on: '2020-12',
  struck: ['Orion'],
  at_risk: 1,
  maybe: 0,
  ...over,
})
const CATALOGUE = [{ dataset: 'Catalogue', version: '7', released_at: '2026-12-30' }]
const REPORTS = [{ dataset: 'Reports', version: '2', released_at: null }]
const risk = (who: string, over: Partial<AtRisk> = {}): AtRisk => ({
  who,
  who_id: null,
  named: 'Orion',
  level: 'dependent',
  struck: 'Sun Orion',
  words: [{ quote: `${who} runs on it`, document: '10-K', date: '2020-10-23', url: 'https://x.test' }],
  impact: '',
  path: [
    { from: who, type: 'needs', relationship: 'uses or needs', to: 'Sun Orion', sources: REPORTS },
    {
      from: 'Attack a',
      type: 'security.went_through',
      relationship: 'went through',
      to: 'Sun Orion',
      sources: CATALOGUE,
    },
  ],
  ...over,
})
const detail = (id: string, over: Partial<Attack> = {}): Attack => ({
  id,
  label: `Attack ${id}`,
  entity_type: 'security.campaign',
  props: {
    description: 'It happened.',
    action: 'Update it.',
    steps: ['First this', 'Then that'],
    likely_to_be_attacked: 'raised',
  },
  core: 'event',
  as_of: null,
  sources: [{ ...CATALOGUE[0], origin: 'reference', url: null, licence: 'L', licence_url: null, credit: 'C' }],
  same: [],
  known_on: '2020-12',
  known_as: 'last seen',
  struck: [
    {
      id: 'object:test:orion',
      label: 'Sun Orion',
      entity_type: 'product',
      relationship: 'went through',
      sources: CATALOGUE,
      proof: [],
      provided_by: [{ id: 'object:test:sun', label: 'Sun', sources: REPORTS }],
    },
  ],
  at_risk: [
    risk('Ann', { impact: 'we would stop' }),
    risk('Bob', { level: 'provider' }),
    risk('Dan', { level: 'kind' }),
  ],
  by: ['Gang'],
  behind: [{ id: 'object:test:gang', label: 'Gang', entity_type: 'security.group', sources: CATALOGUE }],
  ways: 11,
  mentioned: {
    count: 11,
    more: true,
    items: [
      {
        slug: 'ep-1',
        title: 'The week in attacks',
        content_type: 'podcast_episode',
        published: '2024-05-02',
        names: ['Gang', 'Sun Orion'],
      },
    ],
  },
  documented: {
    count: 12,
    documents: [
      {
        id: 'object:test:r1',
        label: 'The Big One, taken apart',
        entity_type: 'security.analysis',
        published: '2021-01-12',
        url: 'https://reports.test/1',
        sources: REPORTS,
      },
    ],
  },
  used: [
    { label: 'Malware', names: ['Worm'] },
    { label: 'Techniques', names: Array.from({ length: 10 }, (_, i) => `Way ${i}`) },
  ],
  measures: [{ id: 'object:test:m1', label: 'Train people', against: 3, sources: CATALOGUE }],
  ...over,
})

const list = vi.mocked(fetchAttacks)
const one = vi.mocked(fetchAttack)
const inventory = vi.mocked(fetchFindings)

async function open() {
  const view = mount(AttacksView)
  await flushPromises()
  return view
}

describe('AttacksView', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    setActivePinia(createPinia())
    list.mockResolvedValue({ total: 2, attacks: [row('a'), row('b')] })
    vi.mocked(fetchKnowledgeTypes).mockResolvedValue({ entity_types: [], relationship_types: [] })
    vi.mocked(fetchKnowledgeDatasets).mockResolvedValue({ datasets: [] })
    one.mockImplementation(async (id) => detail(id))
    // No inventory unless a test gives one: the page then says what it always said.
    inventory.mockRejectedValue(new Error('HTTP 404'))
  })

  it('opens on the latest attack that touches someone', async () => {
    const view = await open()
    expect(list).toHaveBeenCalledWith({ q: '', touching: true, limit: 50, offset: 0, asOf: '' })
    expect(one).toHaveBeenCalledWith('a', '')
    expect(view.get('[data-testid="attack-a"]').text()).toContain('1 at risk')
    expect(view.get('header').text()).toContain('done by Gang')
    expect(view.get('header').text()).toContain('last seen 2020-12')
  })

  it('says who is at risk, how sure that is, and what they say it would do', async () => {
    const view = await open()
    const by = (id: string) => view.get(`[data-testid="risk-${id}"]`).text()
    expect(by('dependent')).toContain('Ann')
    expect(by('dependent')).toContain('“we would stop”')
    expect(by('dependent')).toContain('written 2 months before it was last seen')
    expect(by('provider')).toContain('Bob')
    expect(by('kind')).toContain('Dan')
    expect(view.find('[data-testid="risk-unclear"]').exists()).toBe(false)
    expect(view.find('[data-testid="name-same"]').exists()).toBe(false)
    expect(view.text()).toContain('does not say that anyone here was hit')
  })

  it('says what to do and how it was done', async () => {
    const text = (await open()).get('[data-testid="attack-detail"]').text()
    for (const part of ['First this', 'Update it.', 'Train people', 'counters 3 of its 11 methods', 'Malware: Worm', 'Techniques:', 'and 2 more'])
      expect(text).toContain(part)
  })

  it('shows the path of each answer and who states every step, with the release', async () => {
    const view = await open()
    const path = view.get('[data-testid="risk-dependent"] [data-testid="risk-path"]').text()
    expect(path).toContain('1. Ann uses or needs Sun Orion (Reports, version 2)')
    expect(path).toContain('2. Attack a went through Sun Orion (Catalogue, version 7 (2026-12-30))')
    const on = view.get('[data-testid="attack-struck"]').text()
    expect(on).toContain('What it affects')
    expect(on).toContain('Attack a went through Sun Orion')
    expect(on).toContain('According to Catalogue, version 7 (2026-12-30).')
    expect(view.get('[data-testid="attack-provider"]').text()).toContain('Provided by Sun')
    expect(view.get('[data-testid="attack-provider"]').text()).toContain('according to Reports, version 2.')
    expect(view.get('[data-testid="attack-behind"]').text()).toContain(
      'Gang (according to Catalogue, version 7 (2026-12-30))',
    )
    const docs = view.get('[data-testid="attack-documented"]')
    expect(docs.text()).toContain('Where it is documented (12)')
    expect(docs.get('a').attributes('href')).toBe('https://reports.test/1')
    expect(docs.text()).toContain('2021-01-12 · Reports, version 2')
    expect(view.get('[data-testid="attack-sources"]').text()).toBe(
      'According to Catalogue, version 7 (2026-12-30).',
    )
    const named = view.get('[data-testid="attack-mentioned"]').text()
    expect(named).toContain('Named in what we hold (11 or more)')
    for (const part of ['The week in attacks', '· 2024-05-02', '· names Gang, Sun Orion']) expect(named).toContain(part)
    expect(named).toContain('By the name alone')
  })

  it('reads a condition as something entities have, and says when catalogues are joined', async () => {
    one.mockResolvedValue(
      detail('a', {
        core: 'condition',
        same: [
          { id: 'object:x:1', label: 'Fault One', entity_type: 'security.weakness', props: {}, datasets: ['Other'], why: [] },
        ],
      }),
    )
    const view = await open()
    expect(view.get('header').text()).toContain('in Sun Orion')
    expect(view.get('[data-testid="attack-struck"]').text()).toContain('What has it')
    expect(view.get('[data-testid="attack-sources"]').text()).toContain(
      'One entity in several catalogues: also Fault One in Other.',
    )
  })

  it('reads the list and the open event again as of a day, and says so', async () => {
    const view = await open()
    expect(view.find('[data-testid="attack-as-of"]').exists()).toBe(false)
    one.mockImplementation(async (id, day) => detail(id, { as_of: day || null }))
    await view.get('[data-testid="attacks-as-of"]').setValue('2026-01-03')
    await view.get('[data-testid="attacks-as-of"]').trigger('change')
    await flushPromises()
    expect(list).toHaveBeenLastCalledWith({ q: '', touching: true, limit: 50, offset: 0, asOf: '2026-01-03' })
    expect(one).toHaveBeenLastCalledWith('a', '2026-01-03')
    expect(view.get('[data-testid="attack-as-of"]').text()).toContain('As the catalogues stood on 2026-01-03')
    // The graph reads the catalogues as they are now: a past day is not mixed into it.
    expect(view.find('[data-testid="attack-connections"]').exists()).toBe(false)
    expect(view.get('[data-testid="attack-no-graph"]').text()).toContain('as they are now')
  })

  it('does not open an event for a day whose list no longer has it, however the answers arrive', async () => {
    const view = await open()
    one.mockClear()
    // Two changes of the day in a row: the first list answers late, and with the event still in it.
    let late: (v: { total: number; attacks: AttackRow[] }) => void = () => {}
    const first = new Promise<{ total: number; attacks: AttackRow[] }>((done) => (late = done))
    let asked = 0
    list.mockImplementation(() => (asked++ === 0 ? first : Promise.resolve({ total: 0, attacks: [] })))
    const day = view.get('[data-testid="attacks-as-of"]')
    await day.setValue('2020-01-01')
    await day.trigger('change')
    await day.trigger('change')
    await flushPromises()
    late({ total: 1, attacks: [row('a')] })
    await flushPromises()
    expect(one).not.toHaveBeenCalled()
    expect(view.find('[data-testid="attack-detail"]').exists()).toBe(false)
    // Nothing is waited for any more, and the page says what to do.
    expect(view.text()).toContain('Choose an event.')
  })

  it('does not take no words for no risk', async () => {
    one.mockResolvedValue(detail('a', { at_risk: [] }))
    expect((await open()).get('[data-testid="attack-nobody"]').text()).toContain('does not mean')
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

  it('asks the graph for those potentially affected and draws them as derived lines', async () => {
    one.mockResolvedValue(detail('a', { at_risk: [risk('Ann', { who_id: 'object:test:ann' }), risk('Bob')] }))
    const view = await open()
    const store = useKnowledgeStore()
    vi.spyOn(store, 'hydrate').mockResolvedValue()
    vi.spyOn(store, 'follow').mockResolvedValue(true)
    const node = (id: string) => ({ id, entity_type: 'product', label: id, retired: false, props: {}, sources: [] })
    const line = {
      type: 'potentially_affects',
      from: 'a',
      to: 'object:test:ann',
      props: { rule: 'exposure', level: 'dependent', path: ['Ann uses or needs Sun Orion'] },
      sources: [],
      derived: true as const,
    }
    const asked = vi.mocked(fetchKnowledgeThing).mockImplementation(async (id) =>
      id === 'a'
        ? { id: 'a', nodes: [node('a'), node('object:test:ann')], edges: [line], left: [] }
        : { id, nodes: [node(id)], edges: [], left: [] },
    )
    await view.get('[data-testid="attack-connections"]').trigger('click')
    await flushPromises()
    // The rule is worked out by the graph's reference layer: this page asks for it with the
    // event, and then opens each one it leads to. Bob, whom no catalogue states, is not among
    // them: the layer gives only those it can draw.
    expect(asked.mock.calls).toEqual([
      ['a', { derived: true }],
      ['object:test:ann', { derived: false }],
    ])
    expect([...store.edges.values()]).toEqual([line])
    expect([...store.nodes.keys()]).toEqual(['a', 'object:test:ann'])
    expect(store.focusId).toBe('a')
    asked.mockReset()
  })

  it('shows what a module\'s types say with no word of them on this page', async () => {
    const source = [{ dataset: 'Matrix', version: 'undated', released_at: null }]
    one.mockResolvedValue(
      detail('a', {
        entity_type: 'security.weakness',
        props: {
          number: 'CVE-1',
          listed_on: '2024-02-22',
          used_by_ransomware: 'Known',
          matters_until: '2030-01-01',
          odd: 'not declared',
        },
        known_on: '2024-02-22',
        known_as: 'listed on',
        stated: [
          {
            type: 'security.exploits',
            way: 'in',
            label: 'is exploited by',
            count: 3,
            entities: [
              {
                id: 'object:m:bears',
                label: 'Bears',
                entity_type: 'security.group',
                props: { products: ['ScreenConnect'], references: ['https://www.cisa.gov/a'] },
                sources: source,
              },
            ],
          },
        ],
      }),
    )
    const store = useKnowledgeStore()
    store.kinds = {
      'security.weakness': {
        name: 'security.weakness',
        label: 'Weakness',
        plural: 'Weaknesses',
        definition: '',
        is_not: '',
        properties: [
          { name: 'number', label: 'Number', kind: 'text', definition: '' },
          { name: 'listed_on', label: 'Listed on', kind: 'day', definition: '' },
          { name: 'used_by_ransomware', label: 'Used by ransomware', kind: 'text', definition: '' },
          { name: 'matters_until', label: 'Matters until', kind: 'day', definition: '' },
        ],
      },
    }
    store.linkTypes = {
      'security.exploits': {
        name: 'security.exploits',
        label: 'exploits',
        inverse_label: 'is exploited by',
        definition: '',
        is_not: '',
        properties: [
          { name: 'products', label: 'Product named', kind: 'list', definition: '' },
          { name: 'references', label: 'Reports that say so', kind: 'links', definition: '' },
        ],
      },
    }
    const view = await open()
    const facts = view.get('[data-testid="attack-properties"]').text()
    // The day the page is headed by is not said a second time; the day it is over is said here.
    expect(facts).not.toContain('Listed on')
    expect(facts).toContain('Used by ransomware')
    expect(facts).toContain('Matters until')
    expect(facts).toContain('2030-01-01')
    // The number stands in its own place, and what no type declares is not shown.
    expect(facts).not.toContain('CVE-1')
    expect(facts).not.toContain('not declared')
    const also = view.get('[data-testid="attack-also-stated"]')
    expect(also.get('h3').text()).toBe('Is exploited by')
    expect(also.text()).toContain('Bears')
    expect(also.text()).toContain('according to Matrix, version undated')
    expect(also.text()).toContain('Product named')
    expect(also.text()).toContain('ScreenConnect')
    expect(also.get('a').attributes('href')).toBe('https://www.cisa.gov/a')
    expect(also.text()).toContain('And 2 more.')
  })

  it('says so when the rule\'s lines could not be read, and still opens the graph', async () => {
    one.mockResolvedValue(detail('a'))
    const view = await open()
    const store = useKnowledgeStore()
    vi.spyOn(store, 'hydrate').mockResolvedValue()
    vi.spyOn(store, 'follow').mockResolvedValue(true)
    const asked = vi.mocked(fetchKnowledgeThing).mockRejectedValue(new Error('deadline'))
    await view.get('[data-testid="attack-connections"]').trigger('click')
    await flushPromises()
    expect(view.emitted('go-graph')).toEqual([['a']])
    expect(view.text()).toContain('Those potentially affected could not be drawn: deadline.')
    asked.mockReset()
  })

  it('says which of my assets an event concerns, which it does not reach, and what is not watched', async () => {
    inventory.mockResolvedValue(
      held({ findings: [mine(1, 'a', { only_with: ['Debian Linux'], status: { status: 'fixed', justification: '', by: 'ann', at: 'now' } })] }),
    )
    const view = await open()
    const assets = view.get('[data-testid="attack-assets"]')
    const first = assets.get('[data-testid="attack-asset-1"]').text()
    expect(first).toContain('Broker 5.1 · affected by version')
    expect(first).toContain('First version not affected: 5.19.4')
    expect(first).toContain('The source states this only together with: Debian Linux')
    expect(first).toContain('Watched as Sun Orion (by its identifier) · your answer: fixed')
    expect(assets.get('[data-testid="attack-assets-outside"]').text()).toBe('Not reached, by version: Broker 6.2.3')
    expect(assets.get('[data-testid="attack-assets-watched"]').text()).toContain(
      '1 of your 3 assets are not watched: this says nothing of them.',
    )
    expect(view.get('[data-testid="attack-mine-a"]').text()).toBe('concerns 1 of your assets')
    expect(view.find('[data-testid="attack-mine-b"]').exists()).toBe(false)
    // Another event: nothing of mine is matched to it, and the page says so.
    await view.get('[data-testid="attack-b"]').trigger('click')
    await flushPromises()
    expect(view.get('[data-testid="attack-assets-none"]').text()).toContain('None of the assets you recorded')
    await view.get('[data-testid="attack-go-assets"]').trigger('click')
    expect(view.emitted('go-view')).toEqual([['assets']])
  })

  it('says of a place how near the event is, and that no source says how far it reached', async () => {
    const place = (id: number, over: Partial<Finding>) =>
      mine(id, 'a', { asset: { id, name: `Place ${id}`, version: '' }, fixed_in: [], watch_km: 300, ...over })
    inventory.mockResolvedValue(
      held({
        findings: [
          place(1, { level: 'near_stated_point', distance_km: 114, country_named: false, worked_out: 'the distance between the two points' }),
          place(2, { level: 'in_named_country', distance_km: null, country_named: true }),
        ],
        outside: [],
      }),
    )
    const view = await open()
    const near = view.get('[data-testid="attack-asset-1"]')
    expect(near.text()).toContain('Place 1 · near the point its source gives')
    expect(near.get('[data-testid="attack-asset-reach"]').text()).toBe(
      'About 114 km from the point its source gives (the distance between the two points, worked out here). Its source does not name the country of the place. No source says how far it reached.',
    )
    const named = view.get('[data-testid="attack-asset-2"]')
    expect(named.text()).toContain('Place 2 · in a country its source names')
    expect(named.text()).toContain('Watched by its country, Sun Orion')
    expect(named.get('[data-testid="attack-asset-reach"]').text()).toBe(
      'Its source names the country of the place. No source says how far it reached.',
    )
    expect(view.get('[data-testid="attack-mine-a"]').text()).toBe('concerns 2 of your assets')
  })

  it('says of an area whether the point of the event lies inside its outline', async () => {
    const area = mine(1, 'a', {
      asset: { id: 1, name: 'The Netherlands', version: '' },
      level: 'point_in_area',
      fixed_in: [],
      inside_outline: true,
      country_named: false,
      worked_out: 'whether the point lies inside the outline of the country',
    })
    inventory.mockResolvedValue(held({ findings: [area], outside: [] }))
    const view = await open()
    const row = view.get('[data-testid="attack-asset-1"]')
    expect(row.text()).toContain('The Netherlands · the point its source gives lies inside it')
    expect(row.get('[data-testid="attack-asset-reach"]').text()).toBe(
      'The point its source gives lies inside the outline of the country (worked out here, by a coarse outline). Its source names no country. No source says how far it reached.',
    )
  })

  it('says "not reached" of an asset that the vulnerability of an event leaves outside', async () => {
    // A campaign that targets a vulnerability of a product I run, in a version it does not reach.
    const storm = {
      id: 'storm',
      label: 'Storm',
      entity_type: 'security.campaign',
      number: null,
      known_on: '2025-02-02',
      relationship: 'targets',
      sources: CATALOGUE,
      through: 'flaw',
    }
    list.mockResolvedValue({ total: 1, attacks: [row('storm')] })
    one.mockImplementation(async (id) => detail(id, { label: 'Storm', struck: [] }))
    inventory.mockResolvedValue(
      held({
        findings: [],
        outside: [{ asset: { id: 2, name: 'Broker', version: '6.2.3' }, subject_id: 'flaw' }],
        reached_by: [storm],
      }),
    )
    const view = await open()
    expect(view.get('[data-testid="attack-assets-outside"]').text()).toBe('Not reached, by version: Broker 6.2.3')
    expect(view.find('[data-testid="attack-assets-none"]').exists()).toBe(false)
    // It concerns none of my assets: it is not marked so, and is not among my own events.
    expect(view.find('[data-testid="attack-mine-storm"]').exists()).toBe(false)
    await view.get('[data-testid="attacks-mine"]').setValue(true)
    await flushPromises()
    expect(view.get('[data-testid="attacks-count"]').text()).toBe('0 events that concern your assets, latest first')
  })

  it('does not mark an event as concerning my assets beside a past day', async () => {
    inventory.mockResolvedValue(held())
    const view = await open()
    expect(view.find('[data-testid="attack-mine-a"]').exists()).toBe(true)
    await view.get('[data-testid="attacks-as-of"]').setValue('2024-06-01')
    await flushPromises()
    expect(view.find('[data-testid="attack-mine-a"]').exists()).toBe(false)
  })

  it('does not switch to my own events over what the person asked for meanwhile', async () => {
    // The first list is still on its way when the person asks for every event, and the answer
    // to that comes last.
    type Answer = { total: number; attacks: AttackRow[] }
    const arrive: ((answer: Answer) => void)[] = []
    list.mockImplementation(() => new Promise<Answer>((resolve) => arrive.push(resolve)))
    inventory.mockResolvedValue(held())
    const view = mount(AttacksView)
    await flushPromises()
    await view.get('[data-testid="attacks-touching"]').setValue(false)
    await flushPromises()
    arrive[0]({ total: 0, attacks: [] })
    await flushPromises()
    arrive[1]({ total: 2, attacks: [row('a'), row('b')] })
    await flushPromises()
    expect((view.get('[data-testid="attacks-mine"]').element as HTMLInputElement).checked).toBe(false)
    expect(view.get('[data-testid="attacks-count"]').text()).toBe('2 events, latest first')
    // Nor when the catalogue could not be read at all: that is said, not papered over.
    list.mockReset()
    list.mockRejectedValue(new Error('HTTP 503'))
    const failed = await open()
    expect((failed.get('[data-testid="attacks-mine"]').element as HTMLInputElement).checked).toBe(false)
    expect(failed.get('[role="alert"]').text()).toBe('HTTP 503')
  })

  it('lists an event that reaches my assets through what a finding is about', async () => {
    // A campaign through two vulnerabilities, one of which two of my assets have.
    const storm = {
      id: 'storm',
      label: 'Storm',
      entity_type: 'security.campaign',
      number: null,
      known_on: '2025-02-02',
      relationship: 'targets',
      sources: CATALOGUE,
    }
    one.mockImplementation(async (id) => detail(id, { label: id === 'storm' ? 'Storm' : `Attack ${id}`, struck: [] }))
    inventory.mockResolvedValue(
      held({
        findings: [mine(1, 'flaw'), mine(2, 'flaw'), mine(1, 'other')],
        reached_by: [
          { ...storm, through: 'flaw' },
          { ...storm, through: 'other' },
        ],
      }),
    )
    const view = await open()
    await view.get('[data-testid="attacks-mine"]').setValue(true)
    await flushPromises()
    expect(view.get('[data-testid="attacks-count"]').text()).toBe('3 events that concern your assets, latest first')
    expect(view.findAll('li > button[data-testid^="attack-"]')[0].attributes('data-testid')).toBe('attack-storm')
    // Two assets, however many of its vulnerabilities each has.
    expect(view.get('[data-testid="attack-mine-storm"]').text()).toBe('concerns 2 of your assets')
    expect(view.get('[data-testid="attack-storm"]').text()).toContain('Storm')
    // Its page names my assets through what it is stated of, in the catalogue's word, and
    // says what is not stated.
    expect(one).toHaveBeenLastCalledWith('storm', '')
    const first = view.get('[data-testid="attack-asset-1"]')
    expect(first.text()).toContain('Broker 5.1 · affected by version (N-flaw)')
    expect(first.get('[data-testid="attack-asset-via"]').text()).toBe(
      'Storm targets N-flaw (Catalogue, version 7 (2026-12-30)). That it affects whoever has it is not stated.',
    )
    expect(view.findAll('[data-testid="attack-asset-via"]')).toHaveLength(3)
  })

  it('names an asset as not reached only when nothing of the event reaches it, and once', async () => {
    // An event stated of two vulnerabilities: asset 1 is inside one and outside the other,
    // asset 2 is outside both.
    const through = (subject: string) => ({
      id: 'a',
      label: 'Attack a',
      entity_type: 'security.campaign',
      number: null,
      known_on: '2025-02-02',
      relationship: 'targets',
      sources: CATALOGUE,
      through: subject,
    })
    const out = (asset: number, subject: string) => ({
      asset: { id: asset, name: 'Broker', version: `v${asset}` },
      subject_id: subject,
    })
    inventory.mockResolvedValue(
      held({
        findings: [mine(1, 'flaw', { only_for: ['enterprise'] })],
        outside: [out(1, 'other'), out(2, 'other'), out(2, 'flaw')],
        reached_by: [through('flaw'), through('other')],
      }),
    )
    const view = await open()
    expect(view.get('[data-testid="attack-assets-outside"]').text()).toBe('Not reached, by version: Broker v2')
    expect(view.get('[data-testid="attack-asset-1"]').text()).toContain('The source states this only for: enterprise')
  })

  it('keeps my own list as it is when the catalogue is asked again, and leaves it when nothing of mine is left', async () => {
    inventory.mockResolvedValue(held({ findings: [mine(1, 'mine')] }))
    const view = await open()
    await view.get('[data-testid="attacks-mine"]').setValue(true)
    await flushPromises()
    expect(one).toHaveBeenLastCalledWith('mine', '')
    // The catalogue's list is read again, and is empty: the open event of my list stays.
    list.mockResolvedValue({ total: 0, attacks: [] })
    await view.get('[data-testid="attacks-touching"]').setValue(false)
    await flushPromises()
    expect(view.get('[data-testid="attack-detail"]').text()).toContain('Attack mine')
    expect(one).toHaveBeenLastCalledWith('mine', '')
  })

  it('goes back to the list of the catalogue when I return and nothing of mine is left', async () => {
    inventory.mockResolvedValue(held({ findings: [mine(1, 'mine')] }))
    const kept = mount({
      components: { AttacksView },
      template: '<keep-alive><AttacksView v-if="on" /></keep-alive>',
      data: () => ({ on: true }),
    })
    await flushPromises()
    await kept.get('[data-testid="attacks-mine"]').setValue(true)
    await flushPromises()
    expect(kept.get('[data-testid="attacks-count"]').text()).toContain('1 events that concern your assets')
    // Every asset is removed on another page, and I come back: the switch would be hidden, so
    // the list must not stay narrowed to nothing.
    inventory.mockResolvedValue(held({ assets: [], findings: [], outside: [] }))
    await kept.setData({ on: false })
    await kept.setData({ on: true })
    await flushPromises()
    expect(kept.find('[data-testid="attacks-mine"]').exists()).toBe(false)
    expect(kept.get('[data-testid="attacks-count"]').text()).toBe('2 events, latest first')
  })

  it('lists only the events that concern my assets, the latest first, without asking the catalogue', async () => {
    inventory.mockResolvedValue(
      held({
        findings: [
          mine(1, 'old', { subject: { ...mine(1, 'old').subject, known_on: '2021-05-05' } }),
          mine(1, 'new'),
          mine(2, 'new'),
        ],
      }),
    )
    const view = await open()
    const asked = list.mock.calls.length
    await view.get('[data-testid="attacks-mine"]').setValue(true)
    await flushPromises()
    expect(view.get('[data-testid="attacks-count"]').text()).toBe('2 events that concern your assets, latest first')
    expect(view.findAll('li > button[data-testid^="attack-"]').map((b) => b.attributes('data-testid'))).toEqual([
      'attack-new',
      'attack-old',
    ])
    expect(view.get('[data-testid="attack-mine-new"]').text()).toBe('concerns 2 of your assets')
    // The first of them is opened, since the open event was not one of them.
    expect(one).toHaveBeenLastCalledWith('new', '')
    await view.get('[data-testid="attacks-search"]').setValue('n-old')
    expect(view.findAll('li > button[data-testid^="attack-"]')).toHaveLength(1)
    expect(list.mock.calls.length).toBe(asked)
    // Beside a past day the inventory, which is as it is now, is not offered.
    await view.get('[data-testid="attacks-as-of"]').setValue('2024-06-01')
    await flushPromises()
    expect(view.find('[data-testid="attacks-mine"]').exists()).toBe(false)
    expect(list.mock.calls.length).toBe(asked + 1)
  })

  it('opens on what concerns my assets when no source names anybody at risk', async () => {
    list.mockResolvedValue({ total: 0, attacks: [] })
    inventory.mockResolvedValue(held())
    const view = await open()
    expect((view.get('[data-testid="attacks-mine"]').element as HTMLInputElement).checked).toBe(true)
    expect(view.get('[data-testid="attacks-count"]').text()).toContain('1 events that concern your assets')
    expect(one).toHaveBeenLastCalledWith('a', '')
    expect(view.get('[data-testid="attack-asset-1"]').text()).toContain('Broker 5.1')
    // With somebody named at risk the list stays as it was.
    list.mockResolvedValue({ total: 2, attacks: [row('a'), row('b')] })
    const usual = await open()
    expect((usual.get('[data-testid="attacks-mine"]').element as HTMLInputElement).checked).toBe(false)
  })

  it('takes an answer that is not an inventory for no inventory, and still shows the event', async () => {
    inventory.mockResolvedValue({} as Findings)
    const view = await open()
    expect(view.get('[data-testid="attack-detail"]').text()).toContain('Attack a')
    expect(view.find('[data-testid="attack-assets"]').exists()).toBe(false)
    expect(view.find('[data-testid="attacks-mine"]').exists()).toBe(false)
    // An answer from before "outside" was part of it is read with none.
    inventory.mockResolvedValue({ ...held(), outside: undefined } as unknown as Findings)
    const older = await open()
    expect(older.get('[data-testid="attack-asset-1"]').text()).toContain('Broker 5.1')
    expect(older.find('[data-testid="attack-assets-outside"]').exists()).toBe(false)
  })

  it('says nothing of my assets when there is no inventory, and says so when it is empty', async () => {
    const without = await open()
    expect(without.find('[data-testid="attack-assets"]').exists()).toBe(false)
    expect(without.find('[data-testid="attacks-mine"]').exists()).toBe(false)
    inventory.mockResolvedValue(held({ assets: [], findings: [], outside: [] }))
    const empty = await open()
    expect(empty.get('[data-testid="attack-assets-empty"]').text()).toContain('You have recorded no assets')
    expect(empty.find('[data-testid="attacks-mine"]').exists()).toBe(false)
    // As of a day: the event is read as it stood then, and the inventory is not set beside it.
    inventory.mockResolvedValue(held())
    one.mockImplementation(async (id) => detail(id, { as_of: '2024-06-01' }))
    const past = await open()
    expect(past.find('[data-testid="attack-assets"]').exists()).toBe(false)
  })

  it('leaves nothing on screen when nothing is found', async () => {
    const view = await open()
    list.mockResolvedValue({ total: 0, attacks: [] })
    await view.get('[data-testid="attacks-touching"]').setValue(false)
    await flushPromises()
    expect(list).toHaveBeenLastCalledWith({ q: '', touching: false, limit: 50, offset: 0, asOf: '' })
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

  it('goes from an event to my assets', async () => {
    inventory.mockResolvedValue(held())
    const view = mount(RisksView)
    await flushPromises()
    await view.get('[data-testid="attack-go-assets"]').trigger('click')
    expect(view.find('[data-testid="assets"]').exists()).toBe(true)
    expect(view.find('[data-testid="attacks-view"]').exists()).toBe(false)
  })
})
