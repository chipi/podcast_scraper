// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { Asset, Finding, Findings } from '../../api/assetsApi'

const api = vi.hoisted(() => ({
  fetchFindings: vi.fn(),
  addAsset: vi.fn(),
  removeAsset: vi.fn(),
  importAssets: vi.fn(),
  matchAsset: vi.fn(),
  setFindingStatus: vi.fn(),
}))
vi.mock('../../api/assetsApi', () => api)
const knowledge = vi.hoisted(() => ({ findKnowledge: vi.fn() }))
vi.mock('../../api/knowledgeApi', () => knowledge)

import AssetsView from './AssetsView.vue'

const asset = (id: number, name: string, over: Partial<Asset> = {}): Asset => ({
  id,
  kind: 'software',
  purl: '',
  outline: null,
  country: '',
  lat: null,
  lon: null,
  name,
  version: '5.15.3',
  cpe: '',
  note: '',
  matched: { id: 'object:cpe:a:apache:activemq', label: 'Apache Activemq', how: 'identifier' },
  also_matched: [],
  not_watched: null,
  ...over,
})
const finding = (over: Partial<Finding> = {}): Finding => ({
  id: '1|object:cve:CVE-2023-46604',
  asset: { id: 1, name: 'Broker', version: '5.15.3' },
  matched: { id: 'object:cpe:a:apache:activemq', label: 'Apache Activemq', how: 'identifier' },
  subject: {
    id: 'object:cve:CVE-2023-46604',
    label: 'Deserialization flaw',
    entity_type: 'security.weakness',
    number: 'CVE-2023-46604',
    known_on: '2023-11-02',
    known_as: 'listed on',
    action: 'Apply the update.',
    url: 'https://nvd.nist.gov/vuln/detail/CVE-2023-46604',
  },
  level: 'affected_by_version',
  fixed_in: ['5.15.16'],
  stated_versions: [{ to_excluding: '5.15.16' }, { from: '5.16.0', to_excluding: '5.16.7' }, { exact: '2020.2' }],
  more_versions: 2,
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
  path: [
    {
      from: 'Broker 5.15.3',
      relationship: 'is matched to',
      to: 'Apache Activemq',
      sources: [{ dataset: 'Your inventory', version: 'by its identifier, cpe:2.3:a:apache:activemq', released_at: null }],
    },
    {
      from: 'Deserialization flaw',
      relationship: 'is a weakness in',
      to: 'Apache Activemq',
      sources: [{ dataset: 'NVD', version: '2026-12-31', released_at: '2026-12-31' }],
    },
  ],
  status: null,
  ...over,
})
const state = (over: Partial<Findings> = {}): Findings => ({
  assets: [asset(1, 'Broker'), asset(2, 'Ledger', { matched: null, not_watched: 'it has no identifier' })],
  findings: [
    finding(),
    finding({
      id: '1|x',
      level: 'check_by_hand',
      fixed_in: ['9.0'],
      only_with: ['Debian Linux', 'Canonical Ubuntu Linux'],
      only_for: ['enterprise'],
      conditions_vary: true,
      truncated: true,
      stated_versions: [
        { exact: '2019.4', update: 'hotfix5' },
        { any: 'yes', only_with: 'Microsoft Windows' },
        { unstated: 'yes' },
        { any: 'yes', update: 'sp2' },
        { to_excluding: '9.0', only_for: 'enterprise' },
      ],
      more_versions: 0,
    }),
  ],
  open: 2,
  reached_by: [],
  not_affected_by_version: 3,
  over: 0,
  ...over,
})

async function open() {
  const view = mount(AssetsView)
  await flushPromises()
  return view
}

describe('AssetsView', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    api.fetchFindings.mockResolvedValue(state())
  })

  it('shows the inventory, what is not watched, and each finding with its path and sources', async () => {
    const view = await open()
    expect(view.get('[data-testid="assets-count"]').text()).toBe('2 assets, 1 not watched')
    expect(view.get('[data-testid="asset-2"]').text()).toContain('Not watched: it has no identifier.')
    expect(view.get('[data-testid="asset-1"]').text()).toContain('Watched as Apache Activemq (by its identifier)')
    expect(view.get('[data-testid="findings-count"]').text()).toContain('2 findings, 2 open.')
    expect(view.get('[data-testid="findings-count"]').text()).toContain('3 known vulnerabilities')
    const one = view.get('[data-testid="findings-affected_by_version"]')
    expect(one.text()).toContain('Broker 5.15.3')
    expect(one.text()).toContain('listed on 2023-11-02 · stated as affected: before 5.15.16')
    expect(one.text()).toContain('stated as affected: before 5.15.16; from 5.16.0, before 5.16.7; exactly 2020.2 and 2 more')
    expect(one.get('[data-testid="finding-fixed-in"]').text()).toContain('5.15.16')
    expect(one.text()).toContain('What its source says to do: Apply the update.')
    const path = one.get('[data-testid="finding-path"]').text()
    expect(path).toContain('1. Broker 5.15.3 is matched to Apache Activemq')
    expect(path).toContain('(Your inventory, by its identifier, cpe:2.3:a:apache:activemq)')
    expect(path).toContain('2. Deserialization flaw is a weakness in Apache Activemq (NVD, 2026-12-31 (2026-12-31))')
    expect(view.get('[data-testid="findings-check_by_hand"]').text()).toContain('Check by hand (1)')
    // Each stated range is worded with what the source states beside it.
    const odd = view.get('[data-testid="findings-check_by_hand"]')
    expect(odd.text()).toContain(
      'stated as affected: exactly 2019.4 hotfix5; every version (only with Microsoft Windows); no version stated; every version (with sp2); before 9.0 (only for enterprise)',
    )
    expect(odd.get('[data-testid="finding-only-for"]').text()).toBe('The source states this only for: enterprise')
    // Where the version could not be compared, the ends of the ranges are not called its fix.
    expect(odd.get('[data-testid="finding-fixed-in"]').text()).toBe('The stated ranges end before: 9.0')
    expect(one.get('[data-testid="finding-fixed-in"]').text()).toBe('First version not affected: 5.15.16')
    expect(odd.get('[data-testid="finding-truncated"]').text()).toContain('more ranges than are kept')
    expect(odd.get('[data-testid="finding-conditions-vary"]').text()).toContain('differ from range to range')
    expect(one.find('[data-testid="finding-conditions-vary"]').exists()).toBe(false)
    expect(one.find('[data-testid="finding-truncated"]').exists()).toBe(false)
    // A condition the source states is shown where there is one, and only there.
    expect(one.find('[data-testid="finding-only-with"]').exists()).toBe(false)
    expect(view.get('[data-testid="findings-check_by_hand"] [data-testid="finding-only-with"]').text()).toBe(
      'The source states this only together with: Debian Linux, Canonical Ubuntu Linux',
    )
    expect(view.text()).toContain('It does not say that you were attacked.')
  })

  it('adds an asset, and a file after showing what it holds', async () => {
    const view = await open()
    expect(view.get('[data-testid="asset-add"]').attributes('disabled')).toBeDefined()
    await view.get('[data-testid="asset-name"]').setValue('nginx')
    await view.get('[data-testid="asset-version"]').setValue('1.24.0')
    api.addAsset.mockResolvedValue({ id: 3 })
    await view.get('[data-testid="asset-form"]').trigger('submit')
    await flushPromises()
    expect(api.addAsset).toHaveBeenCalledWith({ kind: 'software', name: 'nginx', version: '1.24.0', cpe: '', note: '' })
    expect((view.get('[data-testid="asset-name"]').element as HTMLInputElement).value).toBe('')
    // Added, and reading the inventory again fails: the form is cleared all the same, so a
    // second press cannot add the asset twice.
    await view.get('[data-testid="asset-name"]').setValue('redis')
    api.fetchFindings.mockRejectedValueOnce(new Error('HTTP 503'))
    await view.get('[data-testid="asset-form"]').trigger('submit')
    await flushPromises()
    expect(view.get('[role="alert"]').text()).toBe('HTTP 503')
    expect((view.get('[data-testid="asset-name"]').element as HTMLInputElement).value).toBe('')
    // A file is read first, and added only when the person says so.
    api.importAssets.mockResolvedValue({ read: 12, added: 10, there_already: 2, applied: false })
    const input = view.get('[data-testid="asset-file"]')
    const picked = { name: 'small.csv', text: async () => 'name\nX' }
    Object.defineProperty(input.element, 'files', { value: [picked] })
    await input.trigger('change')
    await flushPromises()
    expect(api.importAssets).toHaveBeenLastCalledWith('name\nX', false)
    expect(view.get('[data-testid="asset-file-read"]').text()).toContain('12 assets, 10 new, 2 there already')
    await view.get('[data-testid="asset-file-add"]').trigger('click')
    await flushPromises()
    expect(api.importAssets).toHaveBeenLastCalledWith('name\nX', true)
    expect(view.find('[data-testid="asset-file-read"]').exists()).toBe(false)
  })

  it('lets a person pick the entry of an asset that is not watched', async () => {
    const view = await open()
    await view.get('[data-testid="asset-pick-2"]').trigger('click')
    knowledge.findKnowledge.mockResolvedValue({
      entities: [{ id: 'object:cpe:a:x:ledger', label: 'X Ledger', datasets: ['NVD'] }],
    })
    await view.get('[data-testid="asset-picker"] form').trigger('submit')
    await flushPromises()
    expect(knowledge.findKnowledge).toHaveBeenCalledWith('Ledger', 8, 'product')
    api.matchAsset.mockResolvedValue({ matched: true })
    await view.get('[data-testid="asset-entry-object:cpe:a:x:ledger"]').trigger('click')
    await flushPromises()
    expect(api.matchAsset).toHaveBeenCalledWith(2, 'object:cpe:a:x:ledger')
    expect(view.find('[data-testid="asset-picker"]').exists()).toBe(false)
  })

  it('records an answer, asks why for "not affected", and shows what went wrong', async () => {
    const view = await open()
    api.setFindingStatus.mockResolvedValue({ status: 'fixed' })
    const first = view.get('[data-testid="findings-affected_by_version"]')
    await first.get('[data-testid="finding-fixed"]').trigger('click')
    await flushPromises()
    expect(api.setFindingStatus).toHaveBeenLastCalledWith(1, 'object:cve:CVE-2023-46604', 'fixed')
    // "Not affected" asks why first, and sends nothing without a reason.
    await first.get('[data-testid="finding-not_affected"]').trigger('click')
    const why = first.get('[data-testid="finding-reason"]')
    await why.trigger('submit')
    await flushPromises()
    expect(api.setFindingStatus).toHaveBeenCalledTimes(1)
    await why.get('input').setValue('HTTP/2 is off')
    api.fetchFindings.mockResolvedValue(
      state({ findings: [finding({ status: { status: 'not_affected', justification: 'HTTP/2 is off', by: 'ann', at: 'now' } })], open: 0 }),
    )
    await why.trigger('submit')
    await flushPromises()
    expect(api.setFindingStatus).toHaveBeenLastCalledWith(1, 'object:cve:CVE-2023-46604', 'not_affected', 'HTTP/2 is off')
    expect(view.find('[data-testid="finding-reason"]').exists()).toBe(false)
    expect(view.get('[data-testid="finding-status"]').text()).toContain('Not affected: HTTP/2 is off (ann)')
    api.setFindingStatus.mockRejectedValue(new Error("'not affected' says why"))
    await view.get('[data-testid="finding-clear"]').trigger('click')
    await flushPromises()
    expect(view.get('[role="alert"]').text()).toBe("'not affected' says why")
  })

  it('records a place by its country, with coordinates when the person has them', async () => {
    const view = await open()
    expect(view.find('[data-testid="asset-country"]').exists()).toBe(false)
    await view.get('[data-testid="asset-kind-site"]').setValue(true)
    expect(view.find('[data-testid="asset-version"]').exists()).toBe(false)
    await view.get('[data-testid="asset-name"]').setValue('Plant in Van')
    await view.get('[data-testid="asset-country"]').setValue('Turkey')
    await view.get('[data-testid="asset-lat"]').setValue('38.4942')
    await view.get('[data-testid="asset-lon"]').setValue('43.38')
    api.addAsset.mockResolvedValue({ id: 9 })
    await view.get('[data-testid="asset-form"]').trigger('submit')
    await flushPromises()
    expect(api.addAsset).toHaveBeenLastCalledWith({
      kind: 'site',
      name: 'Plant in Van',
      note: '',
      country: 'Turkey',
      lat: 38.4942,
      lon: 43.38,
    })
    // The next one is a place too, until the person says otherwise; without coordinates none are sent.
    expect((view.get('[data-testid="asset-kind-site"]').element as HTMLInputElement).checked).toBe(true)
    await view.get('[data-testid="asset-name"]').setValue('Weekend house')
    await view.get('[data-testid="asset-country"]').setValue('Japan')
    await view.get('[data-testid="asset-form"]').trigger('submit')
    await flushPromises()
    expect(api.addAsset).toHaveBeenLastCalledWith({
      kind: 'site',
      name: 'Weekend house',
      note: '',
      country: 'Japan',
      lat: null,
      lon: null,
    })
  })

  it('watches a whole country as an area, by its name alone when no other is given', async () => {
    const view = await open()
    await view.get('[data-testid="asset-kind-area"]').setValue(true)
    expect(view.find('[data-testid="asset-lat"]').exists()).toBe(false)
    expect(view.find('[data-testid="asset-version"]').exists()).toBe(false)
    expect(view.get('[data-testid="asset-add"]').attributes('disabled')).toBeDefined()
    await view.get('[data-testid="asset-area-country"]').setValue('Netherlands')
    api.addAsset.mockResolvedValue({ id: 5 })
    await view.get('[data-testid="asset-form"]').trigger('submit')
    await flushPromises()
    expect(api.addAsset).toHaveBeenLastCalledWith({ kind: 'area', name: 'Netherlands', note: '', country: 'Netherlands' })
    const netherlands = { id: 'object:iso3166:NLD', label: 'Netherlands', how: 'identifier' as const }
    const storm = finding({
      id: '5|s',
      asset: { id: 5, name: 'Netherlands', version: '' },
      matched: netherlands,
      subject: { ...finding().subject, id: 's', label: 'Storm over Utrecht', number: null },
      level: 'point_in_area',
      fixed_in: [],
      stated_versions: [],
      more_versions: 0,
      inside_outline: true,
      country_named: false,
      worked_out: 'whether the point lies inside the outline of the country',
    })
    api.fetchFindings.mockResolvedValue(
      state({
        assets: [
          asset(5, 'Netherlands', { kind: 'area', version: '', country: 'NLD', outline: true, matched: netherlands }),
          asset(6, 'The Rock', { kind: 'area', version: '', country: 'GIB', outline: false, matched: { ...netherlands, label: 'Gibraltar' } }),
        ],
        findings: [storm, { ...storm, id: '5|f', level: 'in_named_country', inside_outline: null, country_named: true }],
      }),
    )
    const shown = await open()
    expect(shown.get('[data-testid="asset-place-5"]').text()).toBe(
      'A whole country: watched by its name and by points inside its outline.',
    )
    expect(shown.get('[data-testid="asset-place-6"]').text()).toBe(
      'A whole country: watched by its name only. No outline of it is kept here.',
    )
    const inside = shown.get('[data-testid="findings-point_in_area"]')
    expect(inside.text()).toContain('A point inside an area you watch (1)')
    expect(inside.get('[data-testid="finding-reach"]').text()).toBe(
      'The point its source gives lies inside the outline of the country (worked out here, by a coarse outline). Its source names no country.',
    )
    expect(shown.get('[data-testid="findings-in_named_country"] [data-testid="finding-reach"]').text()).toBe(
      'Its source names the country.',
    )
  })

  it('says of a package that the source lists its very version', async () => {
    api.fetchFindings.mockResolvedValue(
      state({
        findings: [
          finding({
            stated_versions: [{ exact: '5.2.19.RELEASE', listed: 'yes' }, { to_excluding: '5.2.20.RELEASE' }],
            more_versions: 0,
          }),
        ],
      }),
    )
    const view = await open()
    expect(view.get('[data-testid="findings-affected_by_version"]').text()).toContain(
      'stated as affected: 5.2.19.RELEASE, which the source lists itself; before 5.2.20.RELEASE',
    )
    expect((view.get('[data-testid="asset-cpe"]').element as HTMLInputElement).placeholder).toContain('pkg:type/name')
    // An asset held against two catalogues says so: its product, and its package beside it.
    api.fetchFindings.mockResolvedValue(
      state({ assets: [asset(1, 'Log4j', { also_matched: ['org.apache.logging.log4j:log4j-core (Maven)'] })] }),
    )
    const both = await open()
    expect(both.get('[data-testid="asset-1"]').text()).toContain(
      'Watched as Apache Activemq (by its identifier), and as org.apache.logging.log4j:log4j-core (Maven)',
    )
  })

  it('refuses coordinates that are not numbers, and does not record the place without them', async () => {
    const view = await open()
    await view.get('[data-testid="asset-kind-site"]').setValue(true)
    await view.get('[data-testid="asset-name"]').setValue('Home')
    await view.get('[data-testid="asset-country"]').setValue('Germany')
    // A decimal comma, and both numbers pasted into one box: dropped in silence, the place would
    // be watched by its country alone and an event near it would be missed.
    for (const [lat, lon] of [
      ['52,52', '13,405'],
      ['52.52, 13.405', ''],
      ['north', '13.4'],
    ]) {
      await view.get('[data-testid="asset-lat"]').setValue(lat)
      await view.get('[data-testid="asset-lon"]').setValue(lon)
      await view.get('[data-testid="asset-form"]').trigger('submit')
      await flushPromises()
      expect(view.get('[role="alert"]').text()).toContain('are numbers, such as 52.52 and 13.405')
    }
    expect(api.addAsset).not.toHaveBeenCalled()
    // What was typed is still there to be corrected.
    expect((view.get('[data-testid="asset-name"]').element as HTMLInputElement).value).toBe('Home')
    await view.get('[data-testid="asset-lat"]').setValue(' 52.52 ')
    await view.get('[data-testid="asset-lon"]').setValue('13.405')
    api.addAsset.mockResolvedValue({ id: 9 })
    await view.get('[data-testid="asset-form"]').trigger('submit')
    await flushPromises()
    expect(api.addAsset).toHaveBeenCalledWith(expect.objectContaining({ lat: 52.52, lon: 13.405 }))
  })

  it('says of a place what a source states and what is worked out here', async () => {
    const quake = {
      id: 'object:usgs:ercis',
      label: 'M 5.8 earthquake, 34 km ESE of Erciş, Turkey',
      entity_type: 'event.disaster',
      number: null,
      known_on: '2026-12-19',
      known_as: 'known on',
      action: '',
      url: null,
    }
    const turkey = { id: 'object:iso3166:TUR', label: 'Turkey', how: 'identifier' as const }
    const iran = { id: 'object:iso3166:IRN', label: 'Iran', how: 'identifier' as const }
    const of = (id: number, name: string, over: Partial<Finding>): Finding =>
      finding({
        id: `${id}|q`,
        asset: { id, name, version: '' },
        subject: quake,
        fixed_in: [],
        stated_versions: [],
        more_versions: 0,
        watch_km: 300,
        path: [],
        ...over,
      })
    api.fetchFindings.mockResolvedValue(
      state({
        assets: [
          asset(1, 'Plant in Van', { kind: 'site', version: '', country: 'TUR', lat: 38.4942, lon: 43.38, matched: turkey }),
          asset(2, 'Weekend house', { kind: 'site', version: '', country: 'JPN', matched: { ...turkey, label: 'Japan' } }),
          asset(3, 'Home', { kind: 'site', version: '', country: 'DEU', matched: null, not_watched: 'no catalogue of events by place is loaded and shown' }),
        ],
        findings: [
          of(1, 'Plant in Van', { level: 'near_stated_point', distance_km: 55, country_named: true, matched: turkey, worked_out: 'the distance between the two points' }),
          of(4, 'Depot in Khoy', { level: 'near_stated_point', distance_km: 114, country_named: false, matched: iran, worked_out: 'the distance between the two points' }),
          of(2, 'Weekend house', { level: 'in_named_country', distance_km: null, country_named: true }),
        ],
        over: 2,
      }),
    )
    const view = await open()
    expect(view.get('[data-testid="asset-1"]').text()).toContain('Plant in Van · Turkey (38.4942, 43.3800)')
    expect(view.get('[data-testid="asset-place-1"]').text()).toBe('Watched by its country and by where it is.')
    expect(view.get('[data-testid="asset-place-2"]').text()).toBe('Watched by its country.')
    expect(view.get('[data-testid="asset-place-3"]').text()).toContain('Not watched: no catalogue of events by place')
    const near = view.get('[data-testid="findings-near_stated_point"]')
    expect(near.text()).toContain('Near the point a source gives (2)')
    expect(near.text()).toContain('No source says how far the event reached.')
    const reaches = near.findAll('[data-testid="finding-reach"]').map((p) => p.text())
    // A day with nothing after it ends without a dangling separator.
    expect(near.text()).toContain('known on 2026-12-19')
    expect(near.text()).not.toContain('2026-12-19 ·')
    expect(reaches).toEqual([
      'About 55 km from the point its source gives (the distance between the two points, worked out here). Its source names the country of your place.',
      'About 114 km from the point its source gives (the distance between the two points, worked out here). Its source does not name the country of your place.',
    ])
    // An event has no number: its name is written once.
    expect(near.text().match(/M 5\.8 earthquake/g)).toHaveLength(2)
    const named = view.get('[data-testid="findings-in_named_country"]')
    expect(named.get('[data-testid="finding-reach"]').text()).toBe('Its source names the country of your place.')
    expect(view.get('[data-testid="findings-over"]').text()).toContain('2 more events')
    // A finding of software says nothing of places.
    api.fetchFindings.mockResolvedValue(state())
    const software = await open()
    expect(software.find('[data-testid="finding-reach"]').exists()).toBe(false)
    expect(software.find('[data-testid="findings-over"]').exists()).toBe(false)
  })

  it('says that the inventory could not be read when the answer is not one', async () => {
    api.fetchFindings.mockResolvedValue({})
    const view = await open()
    expect(view.get('[role="alert"]').text()).toBe('The inventory could not be read.')
    expect(view.find('[data-testid="assets-count"]').exists()).toBe(false)
  })

  it('says so when nothing is stated of what is watched', async () => {
    api.fetchFindings.mockResolvedValue(state({ findings: [], open: 0, not_affected_by_version: 0 }))
    const view = await open()
    expect(view.get('[data-testid="findings-none"]').text()).toContain('says nothing of the ones that are not')
  })
})
