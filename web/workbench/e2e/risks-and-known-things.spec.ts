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
          entity_type: 'security.report',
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
  await page.route('**/api/knowledge/entity**', (route) =>
    json(route, {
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
