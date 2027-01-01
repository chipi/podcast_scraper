// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { Asset, EventOnMap, Finding, Findings } from '../../api/assetsApi'

const api = vi.hoisted(() => ({ fetchFindings: vi.fn(), fetchMap: vi.fn(), fetchOutlines: vi.fn() }))
vi.mock('../../api/assetsApi', () => api)

import MapView from './MapView.vue'

const square = (west: number, south: number): [number, number][][][] => [
  [
    [
      [west, south],
      [west + 4, south],
      [west + 4, south + 4],
      [west, south + 4],
    ],
  ],
]
const OUTLINES = { about: 'Outlines for a test.', outlines: { TUR: square(40, 36), IRN: square(44, 36), NLD: square(3, 50) } }

const asset = (id: number, name: string, over: Partial<Asset>): Asset => ({
  id,
  kind: 'site',
  name,
  version: '',
  cpe: '',
  purl: '',
  note: '',
  outline: null,
  country: 'TUR',
  lat: null,
  lon: null,
  matched: { id: 'object:iso3166:TUR', label: 'Turkey', how: 'identifier' },
  also_matched: [],
  not_watched: null,
  ...over,
})
const finding = (assetId: number, name: string, subject: string, over: Partial<Finding>): Finding => ({
  id: `${assetId}|${subject}`,
  asset: { id: assetId, name, version: '' },
  matched: { id: 'object:iso3166:TUR', label: 'Turkey', how: 'identifier' },
  subject: { id: subject, label: `Event ${subject}`, entity_type: 'event.disaster', number: null, known_on: '2026-12-19', known_as: 'known on', action: '', url: null },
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
  ...over,
})
const event = (id: string, lat: number, lon: number, over = false): EventOnMap => ({
  id,
  label: `Event ${id}`,
  entity_type: 'event.disaster',
  known_on: '2026-12-19',
  lat,
  lon,
  over,
})
const state = (over: Partial<Findings> = {}): Findings => ({
  assets: [
    asset(1, 'Plant in Van', { lat: 38.4942, lon: 43.38 }),
    asset(2, 'Headquarters', {}),
    asset(3, 'The Netherlands', { kind: 'area', country: 'NLD', outline: true, matched: { id: 'object:iso3166:NLD', label: 'Netherlands', how: 'identifier' } }),
  ],
  findings: [
    finding(1, 'Plant in Van', 'quake', {}),
    finding(3, 'The Netherlands', 'storm', {
      level: 'point_in_area',
      distance_km: null,
      inside_outline: true,
      country_named: false,
      watch_km: null,
      worked_out: 'whether the point lies inside the outline of the country',
      matched: { id: 'object:iso3166:NLD', label: 'Netherlands', how: 'identifier' },
    }),
  ],
  open: 2,
  outside: [],
  reached_by: [],
  not_affected_by_version: 0,
  over: 0,
  ...over,
})

async function open() {
  const view = mount(MapView)
  await flushPromises()
  return view
}

describe('MapView', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    api.fetchOutlines.mockResolvedValue(OUTLINES)
    api.fetchFindings.mockResolvedValue(state())
    api.fetchMap.mockResolvedValue({
      events: [event('quake', 38.91, 43.7259), event('storm', 52.09, 5.12), event('sea', -55.9, -124.0), event('old', 38.36, 140.87, true)],
      watch_km: 300,
    })
  })

  it('draws my places with their circle, every event at its point, and the countries', async () => {
    const view = await open()
    expect(view.findAll('path[data-testid^="map-country-"]')).toHaveLength(3)
    // The place is at its longitude and latitude, and its circle is drawn on the globe.
    const place = view.get('[data-testid="map-place-1"] circle')
    expect(Number(place.attributes('cx'))).toBeCloseTo(223.38, 2)
    expect(Number(place.attributes('cy'))).toBeCloseTo(51.5058, 3)
    expect(view.get('[data-testid="map-ring-1"]').attributes('d')).toMatch(/^M[^M]+Z$/)
    // An event that concerns one of mine is marked so; one that is over, too.
    expect(view.get('[data-testid="map-event-quake"]').attributes('data-mine')).toBe('1')
    expect(view.get('[data-testid="map-event-sea"]').attributes('data-mine')).toBeUndefined()
    expect(view.get('[data-testid="map-event-old"]').attributes('data-over')).toBe('true')
    // A line from the place to the event near it, and none to the others.
    expect(view.findAll('[data-testid="map-link"]')).toHaveLength(1)
    // The country of an area I watch, and the one a source names for a place of mine.
    expect(view.get('[data-testid="map-country-NLD"]').attributes('data-watched')).toBe('true')
    expect(view.get('[data-testid="map-country-TUR"]').attributes('data-named')).toBe('true')
    expect(view.get('[data-testid="map-country-IRN"]').attributes('data-named')).toBeUndefined()
    expect(view.get('[data-testid="map-count"]').text()).toBe('4 events give a point; 2 concern your places or areas')
    // What cannot be drawn is said, not left out.
    expect(view.get('[data-testid="map-unplaced-2"]').text()).toContain('no coordinates, so it is not on the map')
    expect(view.get('[data-testid="map-area-3"]').text()).toContain('The Netherlands · a whole country')
  })

  it('says what the map does not say', async () => {
    const view = await open()
    const notes = view.get('[data-testid="map-notes"]').text()
    expect(notes).toContain('no source says how far it reached')
    expect(notes).toContain('300 km around a place of yours, the distance that counts as near, not the reach of anything')
    expect(notes).toContain('No map service is asked.')
  })

  it('tells of an event or a place that is chosen what the findings say', async () => {
    const view = await open()
    expect(view.find('[data-testid="map-nothing-chosen"]').exists()).toBe(true)
    await view.get('[data-testid="map-event-quake"]').trigger('click')
    let detail = view.get('[data-testid="map-detail"]').text()
    expect(detail).toContain('Event quake')
    expect(detail).toContain('at 38.9100, 43.7259')
    expect(detail).toContain('Plant in Van · near the point its source gives')
    expect(detail).toContain('About 55 km from the point its source gives')
    // An event that concerns nothing of mine says so.
    await view.get('[data-testid="map-event-sea"]').trigger('click')
    expect(view.get('[data-testid="map-detail"]').text()).toContain('It concerns none of your places or areas.')
    // One that its source says is over is not held against anything: that is what is said of it,
    // not that it concerns nothing.
    await view.get('[data-testid="map-event-old"]').trigger('click')
    const over = view.get('[data-testid="map-detail"]').text()
    expect(over).toContain('its source says it no longer matters')
    expect(over).toContain('It is not held against your places and areas.')
    expect(over).not.toContain('It concerns none')
    // An area: the point lies inside its outline, and its source names no country.
    await view.get('[data-testid="map-event-storm"]').trigger('keydown.enter')
    detail = view.get('[data-testid="map-detail"]').text()
    expect(detail).toContain('The Netherlands · the point its source gives lies inside it')
    expect(detail).toContain('lies inside the outline of the country (worked out here, by a coarse outline). Its source names no country.')
    // A place, from the list beside the map: its events, each leading to the event.
    await view.get('[data-testid="map-list-1"]').trigger('click')
    detail = view.get('[data-testid="map-detail"]').text()
    expect(detail).toContain('Plant in Van')
    expect(detail).toContain('Turkey · 38.4942, 43.3800')
    expect(detail).toContain('near the point its source gives · about 55 km')
    await view.get('[data-testid="map-detail"] button').trigger('click')
    expect(view.get('[data-testid="map-detail"]').text()).toContain('Event quake')
    // Choosing from the list moves the map there: the event's point is the middle of the view.
    const [x, y, w, h] = view.get('[data-testid="map"]').attributes('viewBox')!.split(' ').map(Number)
    expect(x + w / 2).toBeCloseTo(180 + 43.7259, 3)
    expect(y + h / 2).toBeCloseTo(90 - 38.91, 3)
  })

  it('does not offer a way to an event that is not on the map', async () => {
    // A rule on trade names a country and gives no point: it concerns the place, and is not drawn.
    const rule = finding(1, 'Plant in Van', 'rule', { level: 'in_named_country', distance_km: null })
    api.fetchFindings.mockResolvedValue(state({ findings: [finding(1, 'Plant in Van', 'quake', {}), rule] }))
    const view = await open()
    await view.get('[data-testid="map-list-1"]').trigger('click')
    const detail = view.get('[data-testid="map-detail"]')
    expect(detail.findAll('button').map((b) => b.text())).toEqual(['Event quake'])
    expect(detail.text()).toContain('Event rule · its source gives no point: not on the map')
    // A country is tinted over its own colour, not instead of it: every outline keeps its base.
    expect(view.findAll('path[data-testid^="map-country-"]').every((p) => p.attributes('fill') === 'var(--ps-elevated)')).toBe(true)
  })

  it('can leave out the events that concern none of mine, and moves nearer and farther', async () => {
    const view = await open()
    // It opens on my places, not on the whole world.
    const framed = view.get('[data-testid="map"]').attributes('viewBox')!.split(' ').map(Number)
    expect(framed[2]).toBe(12)
    await view.get('[data-testid="map-whole"]').trigger('click')
    expect(view.get('[data-testid="map"]').attributes('viewBox')).toBe('0 0 360 150')
    await view.get('[data-testid="map-in"]').trigger('click')
    expect(view.get('[data-testid="map"]').attributes('viewBox')!.split(' ').map(Number)[2]).toBe(216)
    await view.get('[data-testid="map-out"]').trigger('click')
    await view.get('[data-testid="map-fit"]').trigger('click')
    expect(view.get('[data-testid="map"]').attributes('viewBox')!.split(' ').map(Number)[2]).toBe(12)
    await view.get('[data-testid="map-other"]').setValue(false)
    expect(view.findAll('g[data-testid^="map-event-"]').map((g) => g.attributes('data-testid'))).toEqual([
      'map-event-quake',
      'map-event-storm',
    ])
  })

  it('says of a place that is not watched why, and not that nothing concerns it', async () => {
    const why = 'no catalogue of events by place is loaded and shown'
    api.fetchFindings.mockResolvedValue(
      state({ assets: [asset(1, 'Plant in Van', { lat: 38.4942, lon: 43.38, not_watched: why })], findings: [] }),
    )
    const view = await open()
    await view.get('[data-testid="map-list-1"]').trigger('click')
    const detail = view.get('[data-testid="map-detail"]').text()
    expect(detail).toContain(`Not watched: ${why}.`)
    expect(detail).not.toContain('No event concerns it now.')
    expect(view.get('[data-testid="map-legend"]').text()).toContain('pale: its source says it is over')
  })

  it('says so when nothing is recorded, and when it cannot be read', async () => {
    api.fetchFindings.mockResolvedValue(state({ assets: [], findings: [] }))
    const empty = await open()
    expect(empty.get('[data-testid="map-empty"]').text()).toContain('You have recorded no place and no area.')
    expect(empty.get('[data-testid="map-fit"]').attributes('disabled')).toBeDefined()
    await empty.get('[data-testid="map-empty"] button').trigger('click')
    expect(empty.emitted('go-view')).toEqual([['assets']])
    api.fetchOutlines.mockRejectedValue(new Error('HTTP 503'))
    const failed = await open()
    expect(failed.get('[role="alert"]').text()).toBe('HTTP 503')
    api.fetchOutlines.mockResolvedValue(OUTLINES)
    api.fetchFindings.mockResolvedValue({})
    const odd = await open()
    expect(odd.get('[role="alert"]').text()).toBe('The inventory could not be read.')
  })
})
