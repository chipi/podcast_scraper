import { expect, test, type Page, type Route } from '@playwright/test'
import { mockSignIn, statusBarCorpusPathInput } from './helpers'

/**
 * The Risks tab, known things in Search, and reference data over the graph: what public
 * catalogues state, and what a rule derives from it.
 *
 * MOCKED, deliberately. The e2e API starts with no dataset loaded, so every one of these surfaces
 * is empty or hidden there, and loading real catalogues would make the assertions move with their
 * publishers. The answers below have the shape the server gives; the server's own answers are
 * proven on rows by `test_db_exposure.py`, `test_db_knowledge_same.py` and the competency tests.
 */
const CATALOGUE = [{ dataset: 'Catalogue', version: '7', released_at: '2026-12-30' }]
const REPORTS = [{ dataset: 'Company reports', version: '2', released_at: null }]
const EVENT_ID = 'object:test:storm'

const json = (route: Route, body: unknown, status = 200) =>
  route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) })

const node = (id: string, label: string, entity_type: string, extra: object = {}) => ({
  id,
  label,
  entity_type,
  retired: false,
  props: {},
  sources: [
    {
      ...CATALOGUE[0],
      origin: 'reference',
      url: 'https://catalogue.test',
      licence: 'Open terms',
      licence_url: null,
      credit: 'The catalogue',
    },
  ],
  ...extra,
})

function event(asOf: string | null) {
  return {
    id: EVENT_ID,
    label: 'Storm',
    entity_type: 'security.campaign',
    core: 'event',
    as_of: asOf,
    props: { description: 'An attack on a product many depend on.' },
    sources: node(EVENT_ID, 'Storm', 'security.campaign').sources,
    same: [],
    known_on: '2026-02-01',
    known_as: 'last seen',
    struck: [
      {
        id: 'object:test:gate',
        label: 'Acme Gate',
        entity_type: 'product',
        relationship: 'went through',
        sources: CATALOGUE,
        proof: [],
        provided_by: [{ id: 'object:test:acme', label: 'Acme', sources: REPORTS }],
      },
    ],
    at_risk: [
      {
        who: 'Harbour Bank',
        who_id: 'object:test:bank',
        named: 'Acme Gate',
        level: 'dependent',
        struck: 'Acme Gate',
        words: [{ quote: 'All our branches run on Acme Gate.', document: 'Annual report', date: '2025-11-01', url: '' }],
        impact: 'we could not open',
        path: [
          { from: 'Harbour Bank', type: 'needs', relationship: 'uses or needs', to: 'Acme Gate', sources: REPORTS },
          { from: 'Storm', type: 'security.went_through', relationship: 'went through', to: 'Acme Gate', sources: CATALOGUE },
        ],
      },
    ],
    by: ['Bears'],
    behind: [{ id: 'object:test:bears', label: 'Bears', entity_type: 'security.group', sources: CATALOGUE }],
    used: [{ label: 'Techniques', names: ['Phishing'] }],
    ways: 3,
    measures: [{ id: 'object:test:m1', label: 'Train people', against: 1, sources: CATALOGUE }],
    documented: {
      count: 1,
      documents: [
        {
          id: 'object:test:r1',
          label: 'Storm, taken apart',
          entity_type: 'security.analysis',
          published: '2026-02-20',
          url: 'https://reports.test/storm',
          sources: CATALOGUE,
        },
      ],
    },
    mentioned: {
      count: 1,
      more: false,
      items: [
        { slug: 'ep-1', title: 'The week in attacks', content_type: 'podcast_episode', published: '2026-02-25', names: ['Bears'] },
      ],
    },
  }
}

async function mockReferenceData(page: Page): Promise<void> {
  await page.route('**/api/knowledge/types', (route) =>
    json(route, {
      entity_types: [
        { name: 'security.group', label: 'Threat group', plural: 'Threat groups', definition: '', is_not: '', core: 'agent' },
        { name: 'security.malware', label: 'Malware', plural: 'Malware', definition: '', is_not: '', core: 'offering' },
        { name: 'security.campaign', label: 'Campaign', plural: 'Campaigns', definition: '', is_not: '', core: 'event', event: true },
      ],
      relationship_types: [
        { name: 'security.uses', label: 'uses', inverse_label: 'is used by', definition: '', is_not: '' },
        { name: 'same_name', label: 'has the same name as', inverse_label: 'has the same name as', definition: '', is_not: '' },
      ],
    }),
  )
  await page.route('**/api/knowledge/datasets', (route) =>
    json(route, { datasets: [{ provider: 'test', dataset_id: 'catalogue', title: 'Catalogue', show: 'yes' }] }),
  )
  await page.route('**/api/knowledge/facts**', (route) => json(route, { total: 0, facts: [] }))
  await page.route('**/api/knowledge/entities**', (route) => {
    const asked = new URL(route.request().url()).searchParams
    const all = [
      { id: 'object:test:bears', entity_type: 'security.group', label: 'Bears', number: 'G9001', retired: false, datasets: ['Catalogue', 'Actors'] },
      { id: 'object:test:bearware', entity_type: 'security.malware', label: 'Bearware', number: null, retired: false, datasets: ['Catalogue'] },
    ]
    const type = asked.get('entity_type')
    return json(route, { entities: all.filter((e) => !type || e.entity_type === type) })
  })
  // One catalogued entity is read from the graph engine's reference layer, as a slice.
  const around = {
      id: 'object:test:bears',
      asked: 'object:test:bears',
      nodes: [
        node('object:test:bears', 'Bears', 'security.group', {
          same: [
            {
              id: 'object:actors:bears',
              label: 'BEARS',
              entity_type: 'security.group',
              props: {},
              datasets: ['Actors'],
              why: [{ with: 'object:test:bears', rule: 'number', basis: 'mitre-attack:G9001' }],
            },
          ],
        }),
        node('object:test:bearware', 'Bearware', 'security.malware'),
        node('object:test:grizzly', 'Grizzly', 'security.group'),
      ],
      edges: [
        { type: 'security.uses', from: 'object:test:bears', to: 'object:test:bearware', props: {}, sources: CATALOGUE },
        { type: 'same_name', from: 'object:test:bears', to: 'object:test:grizzly', props: {}, sources: [] },
      ],
      left: [],
    }
  await page.route('**/api/graph/presets/slice.reference**', (route) =>
    json(route, {
      format: 'graph-slice/1',
      preset: 'slice.reference',
      seed: around.id,
      unknown_seeds: [],
      nodes: around.nodes.map(({ props, ...n }) => ({ ...n, type: 'Object', properties: props })),
      edges: around.edges.map(({ props, ...e }) => ({ ...e, class: 'descriptive', weight: 1, properties: props })),
      items: [],
      groups: [],
      truncated: { reasons: [], fanout_capped: [], groups_left: around.left },
    }),
  )
  await page.route('**/api/attacks?**', (route) => {
    const day = new URL(route.request().url()).searchParams.get('as_of')
    const row = {
      id: EVENT_ID,
      label: 'Storm',
      entity_type: 'security.campaign',
      number: 'C9001',
      known_on: '2026-02-01',
      struck: ['Acme Gate'],
      at_risk: 1,
      maybe: 0,
    }
    return json(route, day === '2020-01-01' ? { total: 0, attacks: [] } : { total: 1, attacks: [row] })
  })
  await page.route('**/api/attacks/one?**', (route) =>
    json(route, event(new URL(route.request().url()).searchParams.get('as_of'))),
  )
}

/** What an asset of software says of a place: nothing. */
const NO_PLACE = { kind: 'software', purl: '', outline: null, country: '', lat: null, lon: null }

test.describe('Risks, known things and reference data (mocked API)', () => {
  test.beforeEach(async ({ page }) => {
    await mockSignIn(page, 'admin')
    await mockReferenceData(page)
    await page.goto('/')
  })

  test('an event says what it affects, who may be affected and by which path, each with its source', async ({
    page,
  }) => {
    await page.getByTestId('main-tab-risks').click()
    await expect(page.getByTestId('attacks-count')).toHaveText('1 events, latest first')
    const detail = page.getByTestId('attack-detail')
    await expect(detail.getByRole('heading', { name: 'Storm' })).toBeVisible()
    await expect(detail).toContainText('last seen 2026-02-01')

    const on = page.getByTestId('attack-struck')
    await expect(on).toContainText('What it affects')
    await expect(on).toContainText('According to Catalogue, version 7 (2026-12-30).')
    await expect(page.getByTestId('attack-provider')).toContainText('Provided by Acme')

    const risk = page.getByTestId('risk-dependent')
    await expect(risk).toContainText('Harbour Bank')
    await expect(risk).toContainText('All our branches run on Acme Gate.')
    await expect(page.getByTestId('risk-impact')).toContainText('we could not open')
    const path = risk.getByTestId('risk-path')
    await expect(path).toContainText('1. Harbour Bank uses or needs Acme Gate')
    await expect(path).toContainText('2. Storm went through Acme Gate')
    await expect(page.getByTestId('attack-detail')).toContainText('does not say that anyone here was hit')

    await expect(page.getByTestId('attack-behind')).toContainText('Bears (according to Catalogue, version 7')
    await expect(detail).toContainText('counters 1 of its 3 methods')
    const documented = page.getByTestId('attack-documented')
    await expect(documented).toContainText('Where it is documented (1)')
    await expect(documented.getByRole('link', { name: 'Storm, taken apart' })).toHaveAttribute(
      'href',
      'https://reports.test/storm',
    )
    const named = page.getByTestId('attack-mentioned')
    await expect(named).toContainText('The week in attacks')
    await expect(named).toContainText('By the name alone')
    await expect(page.getByTestId('attack-sources')).toContainText('According to Catalogue, version 7')
  })

  test('as of a day the page says so and does not offer the graph; a day with nothing shows nothing', async ({
    page,
  }) => {
    await page.getByTestId('main-tab-risks').click()
    await expect(page.getByTestId('attack-connections')).toBeVisible()
    const day = page.getByTestId('attacks-as-of')
    await day.fill('2026-03-01')
    await day.dispatchEvent('change')
    await expect(page.getByTestId('attack-as-of')).toContainText('As the catalogues stood on 2026-03-01')
    await expect(page.getByTestId('attack-connections')).toHaveCount(0)
    await expect(page.getByTestId('attack-no-graph')).toContainText('as they are now')

    await day.fill('2020-01-01')
    await day.dispatchEvent('change')
    await expect(page.getByTestId('attacks-count')).toHaveText('0 events, latest first')
    await expect(page.getByTestId('attack-detail')).toHaveCount(0)
  })

  test('a name that a catalogue holds is offered in Search and opens on the graph as one entity', async ({
    page,
  }) => {
    // Search asks for a corpus before it takes a query.
    await statusBarCorpusPathInput(page).fill('/mock/corpus')
    await page.getByTestId('main-tab-search').click()
    await expect(page.locator('#search-q')).toBeEnabled()
    await page.locator('#search-q').fill('bears')
    const known = page.getByTestId('known-things')
    await expect(known).toContainText('Bears')
    await known.getByTestId('known-object:test:bears').click()

    // On the graph, with what every catalogue says of it, and a key for the lines drawn.
    await expect(page.getByTestId('knowledge-summary')).toContainText('Bears')
    await expect(page.getByTestId('knowledge-key')).toContainText('Solid line: a catalogue states it.')
    await expect(page.getByTestId('knowledge-key')).toContainText('Dashed line: possibly the same entity')
  })

  test('an event says which of my assets it concerns, and leads to them', async ({ page }) => {
    const gate = { id: 'object:test:gate', label: 'Acme Gate', how: 'identifier' }
    await page.route('**/api/assets/findings', (route) =>
      json(route, {
        assets: [
          { id: 1, name: 'Front gate', version: '3.1', cpe: 'cpe:2.3:a:acme:gate', note: '', ...NO_PLACE, matched: gate, not_watched: null },
          { id: 2, name: 'Back gate', version: '4.0', cpe: 'cpe:2.3:a:acme:gate', note: '', ...NO_PLACE, matched: gate, not_watched: null },
          { id: 3, name: 'Ledger', version: '', cpe: '', note: '', ...NO_PLACE, matched: null, not_watched: 'it has no identifier' },
        ],
        findings: [
          {
            id: `1|${EVENT_ID}`,
            asset: { id: 1, name: 'Front gate', version: '3.1' },
            matched: gate,
            subject: { id: EVENT_ID, label: 'Storm', entity_type: 'security.campaign', number: 'C9001', known_on: '2026-02-01', known_as: 'last seen', action: '', url: null },
            level: 'affected_by_version',
            fixed_in: ['3.2'],
            stated_versions: [{ to_excluding: '3.2' }],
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
          },
        ],
        open: 1,
        outside: [{ asset: { id: 2, name: 'Back gate', version: '4.0' }, subject_id: EVENT_ID }],
        reached_by: [],
        not_affected_by_version: 1,
        over: 0,
      }),
    )
    await page.getByTestId('main-tab-risks').click()
    await expect(page.getByTestId(`attack-mine-${EVENT_ID}`)).toHaveText('concerns 1 of your assets')
    const mine = page.getByTestId('attack-assets')
    await expect(mine.getByTestId('attack-asset-1')).toContainText('Front gate 3.1 · affected by version')
    await expect(mine.getByTestId('attack-asset-1')).toContainText('First version not affected: 3.2')
    await expect(mine.getByTestId('attack-assets-outside')).toHaveText('Not reached, by version: Back gate 4.0')
    await expect(mine.getByTestId('attack-assets-watched')).toContainText('1 of your 3 assets are not watched')

    // Only what concerns my assets: the same event, from the inventory's side.
    await page.getByTestId('attacks-mine').check()
    await expect(page.getByTestId('attacks-count')).toHaveText('1 events that concern your assets, latest first')
    // Beside a past day the inventory is not shown: it is as it is now.
    await page.getByTestId('attacks-as-of').fill('2026-06-30')
    await expect(page.getByTestId('attack-as-of')).toBeVisible()
    await expect(page.getByTestId('attack-assets')).toHaveCount(0)
    await page.getByTestId('attacks-as-of').fill('')
    await page.getByTestId('attack-go-assets').click()
    await expect(page.getByTestId('assets-count')).toHaveText('3 assets, 1 not watched')
  })

  test('the map draws my places and the events that give a point, and asks nobody for a map', async ({
    page,
  }) => {
    const asked: string[] = []
    page.on('request', (request) => {
      const host = new URL(request.url()).hostname
      if (!['127.0.0.1', 'localhost'].includes(host)) asked.push(request.url())
    })
    const box = (west: number, south: number) => [[[[west, south], [west + 6, south], [west + 6, south + 5], [west, south + 5]]]]
    const turkey = { id: 'object:iso3166:TUR', label: 'Turkey', how: 'identifier' }
    await page.route('**/api/assets/outlines', (route) =>
      json(route, { about: 'Outlines for a test.', outlines: { TUR: box(40, 36), IRN: box(46, 34), NLD: box(3, 50) } }),
    )
    await page.route('**/api/assets/map', (route) =>
      json(route, {
        events: [
          { id: 'q', label: 'M 5.8 earthquake, 34 km ESE of Erciş, Turkey', entity_type: 'event.disaster', known_on: '2026-12-19', lat: 38.91, lon: 43.7259, over: false },
          { id: 'old', label: 'An earthquake of last year', entity_type: 'event.disaster', known_on: '2025-06-01', lat: 38.4, lon: 44.0, over: true },
        ],
        watch_km: 300,
      }),
    )
    await page.route('**/api/assets/findings', (route) =>
      json(route, {
        assets: [
          { id: 7, kind: 'site', name: 'Plant in Van', version: '', cpe: '', purl: '', outline: null, note: '', country: 'TUR', lat: 38.4942, lon: 43.38, matched: turkey, also_matched: [], not_watched: null },
          { id: 8, kind: 'area', name: 'Netherlands', version: '', cpe: '', purl: '', outline: true, note: '', country: 'NLD', lat: null, lon: null, matched: { ...turkey, id: 'object:iso3166:NLD', label: 'Netherlands' }, also_matched: [], not_watched: null },
        ],
        findings: [
          {
            id: '7|q',
            asset: { id: 7, name: 'Plant in Van', version: '' },
            matched: turkey,
            subject: { id: 'q', label: 'M 5.8 earthquake, 34 km ESE of Erciş, Turkey', entity_type: 'event.disaster', number: null, known_on: '2026-12-19', known_as: 'known on', action: '', url: null },
            level: 'near_stated_point',
            fixed_in: [],
            stated_versions: [],
            more_versions: 0,
            every_version: false,
            only_with: [],
            only_for: [],
            conditions_vary: false,
            truncated: false,
            distance_km: 55,
            inside_outline: null,
            country_named: true,
            watch_km: 300,
            worked_out: 'the distance between the two points',
            path: [],
            status: null,
          },
        ],
        open: 1,
        outside: [],
        reached_by: [],
        not_affected_by_version: 0,
        over: 1,
      }),
    )
    await page.getByTestId('main-tab-risks').click()
    await page.waitForLoadState('networkidle')
    asked.length = 0
    await page.getByTestId('risks-map').click()
    await expect(page.getByTestId('map-count')).toHaveText('2 events give a point; 1 concern your places or areas')
    await expect(page.locator('path[data-testid^="map-country-"]')).toHaveCount(3)
    await expect(page.getByTestId('map-country-NLD')).toHaveAttribute('data-watched', 'true')
    await expect(page.getByTestId('map-ring-7')).toBeVisible()
    await expect(page.getByTestId('map-link')).toHaveCount(1)
    // The event that concerns my place, chosen on the map itself.
    await page.getByTestId('map-event-q').click()
    await expect(page.getByTestId('map-detail')).toContainText('Plant in Van · near the point its source gives')
    await expect(page.getByTestId('map-detail')).toContainText('About 55 km from the point its source gives')
    // One that its source says is over is held against nothing, and is said to be so.
    await page.getByTestId('map-event-old').click()
    await expect(page.getByTestId('map-detail')).toContainText('It is not held against your places and areas.')
    // Nearer with the wheel: the map moves, and the place stays under the pointer.
    const place = page.getByTestId('map-place-7')
    const before = await place.boundingBox()
    await page.mouse.move(before!.x + before!.width / 2, before!.y + before!.height / 2)
    await page.mouse.wheel(0, -300)
    const after = await place.boundingBox()
    expect(Math.abs(after!.x + after!.width / 2 - (before!.x + before!.width / 2))).toBeLessThan(3)
    expect(Math.abs(after!.y + after!.height / 2 - (before!.y + before!.height / 2))).toBeLessThan(3)
    await expect(page.getByTestId('map-notes')).toContainText('No map service is asked.')
    expect(asked).toEqual([])
  })

  test('my assets: a place is recorded by its country and point, and its finding says what is worked out', async ({
    page,
  }) => {
    const turkey = { id: 'object:iso3166:TUR', label: 'Turkey', how: 'identifier' }
    const sent: unknown[] = []
    let added = false
    await page.route('**/api/assets', (route) => {
      sent.push(route.request().postDataJSON())
      added = true
      return json(route, { id: 7 })
    })
    await page.route('**/api/assets/findings', (route) =>
      json(route, {
        assets: added
          ? [{ id: 7, kind: 'site', name: 'Plant in Van', version: '', cpe: '', purl: '', outline: null, note: '', country: 'TUR', lat: 38.4942, lon: 43.38, matched: turkey, not_watched: null }]
          : [],
        findings: added
          ? [
              {
                id: '7|q',
                asset: { id: 7, name: 'Plant in Van', version: '' },
                matched: turkey,
                subject: { id: 'object:usgs:q', label: 'M 5.8 earthquake, 34 km ESE of Erciş, Turkey', entity_type: 'event.disaster', number: null, known_on: '2026-12-19', known_as: 'known on', action: '', url: null },
                level: 'near_stated_point',
                fixed_in: [],
                stated_versions: [],
                more_versions: 0,
                every_version: false,
                only_with: [],
                only_for: [],
                conditions_vary: false,
                truncated: false,
                distance_km: 55,
                inside_outline: null,
                country_named: true,
                watch_km: 300,
                worked_out: 'the distance between the two points',
                path: [
                  { from: 'Plant in Van', relationship: 'is at', to: '38.4942, 43.3800 (Turkey)', sources: [{ dataset: 'Your inventory', version: 'as you recorded it', released_at: null }] },
                  { from: 'M 5.8 earthquake, 34 km ESE of Erciş, Turkey', relationship: 'is at', to: '38.9100, 43.7259', sources: CATALOGUE },
                ],
                status: null,
              },
            ]
          : [],
        open: added ? 1 : 0,
        outside: [],
        reached_by: [],
        not_affected_by_version: 0,
        over: 2,
      }),
    )
    await page.getByTestId('main-tab-risks').click()
    await page.getByTestId('risks-assets').click()
    await page.getByTestId('asset-kind-site').check()
    await page.getByTestId('asset-name').fill('Plant in Van')
    await page.getByTestId('asset-country').fill('Turkey')
    // A decimal comma is refused in the form: dropped, the place would be watched by country alone.
    await page.getByTestId('asset-lat').fill('38,4942')
    await page.getByTestId('asset-lon').fill('43.38')
    await page.getByTestId('asset-add').click()
    await expect(page.getByRole('alert')).toContainText('are numbers, such as 52.52 and 13.405')
    expect(sent).toEqual([])
    await page.getByTestId('asset-lat').fill('38.4942')
    await page.getByTestId('asset-add').click()
    await expect(page.getByTestId('asset-7')).toContainText('Plant in Van · Turkey (38.4942, 43.3800)')
    expect(sent).toEqual([{ kind: 'site', name: 'Plant in Van', note: '', country: 'Turkey', lat: 38.4942, lon: 43.38 }])
    await expect(page.getByTestId('asset-place-7')).toHaveText('Watched by its country and by where it is.')
    const near = page.getByTestId('findings-near_stated_point')
    await expect(near.getByTestId('finding-reach')).toHaveText(
      'About 55 km from the point its source gives (the distance between the two points, worked out here). Its source names the country of your place.',
    )
    await expect(near).toContainText('No source says how far the event reached.')
    await expect(near.getByTestId('finding-path')).toContainText('2. M 5.8 earthquake, 34 km ESE of Erciş, Turkey is at 38.9100, 43.7259')
    await expect(page.getByTestId('findings-over')).toContainText('2 more events')
  })

  test('my assets: a finding with its path, and an answer that is sent as given', async ({ page }) => {
    const finding = {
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
        url: null,
      },
      level: 'affected_by_version',
      fixed_in: ['5.15.16'],
      stated_versions: [{ to_excluding: '5.15.16' }],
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
      path: [
        { from: 'Broker 5.15.3', relationship: 'is matched to', to: 'Apache Activemq', sources: [{ dataset: 'Your inventory', version: 'by its identifier', released_at: null }] },
        { from: 'Deserialization flaw', relationship: 'is a weakness in', to: 'Apache Activemq', sources: CATALOGUE },
      ],
      status: null as null | { status: string; justification: string; by: string; at: string },
    }
    const sent: unknown[] = []
    await page.route('**/api/assets/findings', (route) =>
      json(route, {
        assets: [
          { id: 1, name: 'Broker', version: '5.15.3', cpe: 'cpe:2.3:a:apache:activemq', note: '', ...NO_PLACE, matched: finding.matched, not_watched: null },
          { id: 2, name: 'Ledger', version: '3.2', cpe: '', note: '', ...NO_PLACE, matched: null, not_watched: 'it has no identifier, and no catalogue entry was picked for it' },
        ],
        findings: [finding],
        open: finding.status ? 0 : 1,
        not_affected_by_version: 4,
        over: 0,
      }),
    )
    await page.route('**/api/assets/findings/status', (route) => {
      const said = route.request().postDataJSON()
      sent.push(said)
      finding.status = { status: said.status, justification: said.justification, by: 'ada', at: 'now' }
      return json(route, { status: said.status })
    })

    await page.getByTestId('main-tab-risks').click()
    await page.getByTestId('risks-assets').click()
    await expect(page.getByTestId('assets-count')).toHaveText('2 assets, 1 not watched')
    await expect(page.getByTestId('asset-2')).toContainText('Not watched: it has no identifier')
    await expect(page.getByTestId('findings-count')).toContainText('1 findings, 1 open.')
    const one = page.getByTestId('findings-affected_by_version')
    await expect(one).toContainText('stated as affected: before 5.15.16')
    await expect(one.getByTestId('finding-fixed-in')).toContainText('5.15.16')
    await expect(one.getByTestId('finding-path')).toContainText('1. Broker 5.15.3 is matched to Apache Activemq')
    await expect(one.getByTestId('finding-path')).toContainText('2. Deserialization flaw is a weakness in Apache Activemq')

    // "Not affected" asks why, and is sent with the reason.
    await one.getByTestId('finding-not_affected').click()
    await one.getByTestId('finding-reason').getByRole('textbox').fill('the broker is not reachable')
    await one.getByTestId('finding-reason').getByRole('button', { name: 'Save' }).click()
    await expect(one.getByTestId('finding-status')).toContainText('Not affected: the broker is not reachable (ada)')
    expect(sent).toEqual([
      { asset_id: 1, subject_id: 'object:cve:CVE-2023-46604', status: 'not_affected', justification: 'the broker is not reachable' },
    ])
    await expect(page.getByTestId('findings-count')).toContainText('1 findings, 0 open.')
  })

  test('reference data is found by entity type over the graph', async ({ page }) => {
    await page.getByTestId('main-tab-graph').click()
    const type = page.getByTestId('knowledge-type')
    await expect(type.locator('option')).toHaveText(['Any type', 'Campaign', 'Malware', 'Threat group'])
    await page.getByTestId('knowledge-search').fill('bear')
    const results = page.getByTestId('knowledge-results').getByRole('option')
    await expect(results).toHaveCount(2)
    await type.selectOption({ label: 'Malware' })
    await expect(results).toHaveCount(1)
    await expect(results.first()).toContainText('Bearware')
  })
})
