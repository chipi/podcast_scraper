<script setup lang="ts">
/**
 * A map of the inventory's places and of the events that give a point. Drawn here from the
 * country outlines the platform ships: no map service is asked, so nobody learns which part of
 * the world is looked at, or where a place is.
 *
 * It shows where things are, and no more: an event is drawn at the one point its source gives,
 * and a circle around a place is the distance that counts as near, not the reach of anything.
 */
import { computed, onMounted, ref } from 'vue'

import {
  fetchFindings,
  fetchMap,
  fetchOutlines,
  type EventOnMap,
  type Finding,
  type Findings,
} from '../../api/assetsApi'
import { LEVEL_WORDS, reach } from '../../utils/findingWords'
import {
  around,
  circle,
  clamped,
  outlinePath,
  pathOf,
  project,
  WHOLE,
  zoomed,
  type LonLat,
  type View,
} from '../../utils/mapGeometry'

const emit = defineEmits<{ 'go-view': [id: string] }>()

const outlines = ref<Record<string, LonLat[][][]>>({})
const about = ref('')
const held = ref<Findings | null>(null)
const events = ref<EventOnMap[]>([])
const watchKm = ref(300)
const error = ref<string | null>(null)
const loading = ref(true)
const view = ref<View>({ ...WHOLE })
const chosen = ref<{ kind: 'event' | 'asset'; id: string } | null>(null)
const showOther = ref(true)
const frame = ref<SVGSVGElement | null>(null)

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

async function load(): Promise<void> {
  loading.value = true
  try {
    const [shapes, mine, drawn] = await Promise.all([fetchOutlines(), fetchFindings(), fetchMap()])
    outlines.value = shapes.outlines ?? {}
    about.value = shapes.about ?? ''
    held.value = Array.isArray(mine?.assets) && Array.isArray(mine.findings) ? mine : null
    events.value = Array.isArray(drawn?.events) ? drawn.events : []
    watchKm.value = drawn?.watch_km ?? 300
    error.value = held.value ? null : 'The inventory could not be read.'
    fit()
  } catch (e) {
    error.value = message(e)
  } finally {
    loading.value = false
  }
}

/** The findings of places and areas, by the event each is about. */
const byEvent = computed(() => {
  const by = new Map<string, Finding[]>()
  for (const f of held.value?.findings ?? []) {
    if (f.country_named !== null) by.set(f.subject.id, [...(by.get(f.subject.id) ?? []), f])
  }
  return by
})

const places = computed(() => (held.value?.assets ?? []).filter((a) => a.kind === 'site'))
const areas = computed(() => (held.value?.assets ?? []).filter((a) => a.kind === 'area'))
/** The places that have coordinates, each with its point and its circle of "near". */
const drawnPlaces = computed(() =>
  places.value
    .filter((a) => a.lat !== null && a.lon !== null)
    .map((a) => ({
      asset: a,
      ...project(a.lon as number, a.lat as number),
      ring: pathOf(circle(a.lat as number, a.lon as number, watchKm.value), true),
    })),
)
const unplaced = computed(() => places.value.filter((a) => a.lat === null || a.lon === null))
const watched = computed(() => new Set(areas.value.map((a) => a.country)))
/** Countries of a place or an area of mine that a source of some event names. */
const named = computed(
  () =>
    new Set(
      (held.value?.findings ?? [])
        .filter((f) => f.country_named)
        .map((f) => f.matched.id.replace('object:iso3166:', '')),
    ),
)
const countries = computed(() =>
  Object.entries(outlines.value).map(([code, shape]) => ({ code, d: outlinePath(shape) })),
)
const drawnEvents = computed(() =>
  events.value
    .map((e) => ({ event: e, ...project(e.lon, e.lat), mine: byEvent.value.get(e.id) ?? [] }))
    .filter((e) => showOther.value || e.mine.length)
    // Those that concern me are drawn last, on top.
    .sort((a, b) => a.mine.length - b.mine.length),
)
/** A line from a place to each event whose point is near it. */
const links = computed(() =>
  drawnEvents.value.flatMap((e) =>
    e.mine
      .filter((f) => f.level === 'near_stated_point')
      .flatMap((f) => {
        const place = drawnPlaces.value.find((p) => p.asset.id === f.asset.id)
        const far = place ? Math.abs(place.asset.lon! - e.event.lon) > 180 : true
        return place && !far ? [{ id: f.id, x1: place.x, y1: place.y, x2: e.x, y2: e.y }] : []
      }),
  ),
)
const counts = computed(() => ({
  mine: events.value.filter((e) => byEvent.value.has(e.id)).length,
  all: events.value.length,
  over: events.value.filter((e) => e.over).length,
}))

/** The event that is chosen, with the findings of mine about it. */
const eventDetail = computed(() => {
  const at = chosen.value
  const event = at?.kind === 'event' ? events.value.find((e) => e.id === at.id) : undefined
  return event ? { event, findings: byEvent.value.get(event.id) ?? [] } : null
})

/** The place or area that is chosen, with the findings about it. */
const assetDetail = computed(() => {
  const at = chosen.value
  const asset = at?.kind === 'asset' ? (held.value?.assets ?? []).find((a) => String(a.id) === at.id) : undefined
  if (!asset) return null
  const findings = (held.value?.findings ?? []).filter((f) => f.asset.id === asset.id && f.country_named !== null)
  return { asset, findings }
})

/** A size on the map that looks the same however near the view is. */
const unit = computed(() => view.value.w / 360)
const box = computed(() => `${view.value.x} ${view.value.y} ${view.value.w} ${view.value.h}`)

/** The shape of the frame the map is drawn in, as a view of that shape; the map's own without one. */
function shape(): View {
  const rect = frame.value?.getBoundingClientRect()
  return rect && rect.width && rect.height ? { x: 0, y: 0, w: rect.width, h: rect.height } : WHOLE
}

function fit(): void {
  const points: LonLat[] = drawnPlaces.value.map((p) => [p.asset.lon as number, p.asset.lat as number])
  view.value = points.length ? around(points, shape()) : { ...WHOLE }
}

function whole(): void {
  view.value = { ...WHOLE }
}

/**
 * The point of the map under a place on the screen. Read from the drawing's own transform: the
 * map keeps its shape inside its frame, so there may be empty bands beside it, and a plain
 * share of the frame's width and height would be off by them.
 */
function under(event: { clientX: number; clientY: number }): { x: number; y: number } {
  const middle = { x: view.value.x + view.value.w / 2, y: view.value.y + view.value.h / 2 }
  const drawing = frame.value?.getScreenCTM?.()
  if (!drawing) return middle
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(drawing.inverse())
  return Number.isFinite(point.x) && Number.isFinite(point.y) ? { x: point.x, y: point.y } : middle
}

function zoom(factor: number, at?: { clientX: number; clientY: number }): void {
  const point = at ? under(at) : { x: view.value.x + view.value.w / 2, y: view.value.y + view.value.h / 2 }
  view.value = zoomed(view.value, factor, point.x, point.y)
}

function wheel(event: WheelEvent): void {
  zoom(event.deltaY < 0 ? 0.8 : 1.25, event)
}

let dragged: { x: number; y: number } | null = null

function down(event: PointerEvent): void {
  dragged = { x: event.clientX, y: event.clientY }
}

function move(event: PointerEvent): void {
  if (!dragged) return
  // Both ends of the move in the map's own measure: the map then follows the pointer exactly.
  const from = under({ clientX: dragged.x, clientY: dragged.y })
  const to = under(event)
  dragged = { x: event.clientX, y: event.clientY }
  view.value = clamped({ ...view.value, x: view.value.x - (to.x - from.x), y: view.value.y - (to.y - from.y) })
}

function up(): void {
  dragged = null
}

/** The countries that are tinted: an area I watch, or one a source names for something of mine. */
const tinted = computed(() =>
  countries.value
    .filter((c) => watched.value.has(c.code) || named.value.has(c.code))
    .map((c) => ({ ...c, fill: watched.value.has(c.code) ? 'var(--ps-primary)' : 'var(--ps-danger)' })),
)

/** Move the view to a point, nearer when the whole world is shown. */
function focus(lon: number, lat: number): void {
  const w = Math.min(view.value.w, 60)
  const h = (w * view.value.h) / view.value.w
  const { x, y } = project(lon, lat)
  view.value = clamped({ x: x - w / 2, y: y - h / 2, w, h })
}

function choose(kind: 'event' | 'asset', id: string): void {
  chosen.value = { kind, id }
  if (kind === 'event') {
    const event = events.value.find((e) => e.id === id)
    if (event) focus(event.lon, event.lat)
    return
  }
  const place = drawnPlaces.value.find((p) => String(p.asset.id) === id)
  if (place) focus(place.asset.lon as number, place.asset.lat as number)
}

/** Whether an event is on the map: only one whose source gives a point is. */
function drawn(id: string): boolean {
  return events.value.some((e) => e.id === id)
}

onMounted(() => void load())
</script>

<template>
  <div class="flex min-h-0 flex-1 gap-4 text-sm" data-testid="map-view" :aria-busy="loading">
    <div class="flex min-w-0 flex-1 flex-col gap-2">
      <div class="flex flex-wrap items-center gap-2 text-xs">
        <button type="button" class="rounded border border-border px-2 py-1 hover:bg-overlay" data-testid="map-in" aria-label="Nearer" @click="zoom(0.6)">+</button>
        <button type="button" class="rounded border border-border px-2 py-1 hover:bg-overlay" data-testid="map-out" aria-label="Farther" @click="zoom(1.6)">−</button>
        <button type="button" class="rounded border border-border px-2 py-1 hover:bg-overlay" data-testid="map-fit" :disabled="!drawnPlaces.length" @click="fit()">My places</button>
        <button type="button" class="rounded border border-border px-2 py-1 hover:bg-overlay" data-testid="map-whole" @click="whole()">The world</button>
        <label class="flex items-center gap-1 text-muted">
          <input v-model="showOther" type="checkbox" data-testid="map-other">
          Events that concern none of mine
        </label>
        <span class="text-muted" data-testid="map-count">
          {{ counts.all }} events give a point; {{ counts.mine }} concern your places or areas
        </span>
      </div>
      <p v-if="error" class="rounded border border-danger p-2 text-xs text-danger" role="alert">{{ error }}</p>
      <svg
        ref="frame"
        :viewBox="box"
        class="min-h-0 w-full flex-1 touch-none rounded border border-border bg-surface"
        role="img"
        aria-label="A map of your places and of the events that give a point"
        data-testid="map"
        @wheel.prevent="wheel"
        @pointerdown="down"
        @pointermove="move"
        @pointerup="up"
        @pointerleave="up"
      >
        <path
          v-for="c in countries"
          :key="c.code"
          :d="c.d"
          fill="var(--ps-elevated)"
          fill-rule="evenodd"
          stroke="var(--ps-border)"
          :stroke-width="unit * 0.25"
          :data-testid="`map-country-${c.code}`"
          :data-watched="watched.has(c.code) || undefined"
          :data-named="named.has(c.code) || undefined"
        />
        <path
          v-for="c in tinted"
          :key="`tint-${c.code}`"
          :d="c.d"
          :fill="c.fill"
          fill-opacity="0.3"
          fill-rule="evenodd"
          pointer-events="none"
        />
        <path
          v-for="p in drawnPlaces"
          :key="`ring-${p.asset.id}`"
          :d="p.ring"
          fill="var(--ps-primary)"
          fill-opacity="0.08"
          stroke="var(--ps-primary)"
          :stroke-width="unit * 0.5"
          :stroke-dasharray="`${unit * 2} ${unit * 2}`"
          :data-testid="`map-ring-${p.asset.id}`"
        />
        <line
          v-for="l in links"
          :key="l.id"
          :x1="l.x1"
          :y1="l.y1"
          :x2="l.x2"
          :y2="l.y2"
          stroke="var(--ps-danger)"
          :stroke-width="unit * 0.6"
          data-testid="map-link"
        />
        <g
          v-for="e in drawnEvents"
          :key="e.event.id"
          role="button"
          tabindex="0"
          :aria-label="`${e.event.label}, ${e.event.known_on}`"
          :data-testid="`map-event-${e.event.id}`"
          :data-mine="e.mine.length || undefined"
          :data-over="e.event.over || undefined"
          class="cursor-pointer"
          @click.stop="chosen = { kind: 'event', id: e.event.id }"
          @keydown.enter="chosen = { kind: 'event', id: e.event.id }"
          @pointerdown.stop
        >
          <rect
            :x="e.x - unit * 1.6"
            :y="e.y - unit * 1.6"
            :width="unit * 3.2"
            :height="unit * 3.2"
            :transform="`rotate(45 ${e.x} ${e.y})`"
            :fill="e.mine.length ? 'var(--ps-danger)' : 'var(--ps-muted)'"
            :fill-opacity="e.event.over ? 0.3 : 0.9"
            stroke="var(--ps-surface)"
            :stroke-width="unit * 0.4"
          />
        </g>
        <g
          v-for="p in drawnPlaces"
          :key="p.asset.id"
          role="button"
          tabindex="0"
          :aria-label="p.asset.name"
          :data-testid="`map-place-${p.asset.id}`"
          class="cursor-pointer"
          @click.stop="chosen = { kind: 'asset', id: String(p.asset.id) }"
          @keydown.enter="chosen = { kind: 'asset', id: String(p.asset.id) }"
          @pointerdown.stop
        >
          <circle
            :cx="p.x"
            :cy="p.y"
            :r="unit * 1.8"
            fill="var(--ps-primary)"
            stroke="var(--ps-surface)"
            :stroke-width="unit * 0.5"
          />
        </g>
      </svg>
      <p class="text-xs text-muted" data-testid="map-notes">
        An event is drawn at the one point its source gives: no source says how far it reached. A dashed circle is
        {{ watchKm }} km around a place of yours, the distance that counts as near, not the reach of anything.
        Country outlines: Natural Earth, 1:50 million, drawn here. No map service is asked.
      </p>
    </div>

    <aside class="flex w-80 shrink-0 flex-col gap-3 overflow-y-auto text-xs" data-testid="map-side">
      <section v-if="eventDetail" data-testid="map-detail">
        <h3 class="text-sm font-semibold text-surface-foreground">{{ eventDetail.event.label }}</h3>
        <p class="text-muted">
          known {{ eventDetail.event.known_on }} · at {{ eventDetail.event.lat.toFixed(4) }},
          {{ eventDetail.event.lon.toFixed(4)
          }}<template v-if="eventDetail.event.over"> · its source says it no longer matters</template>
        </p>
        <p v-if="eventDetail.event.over" class="mt-1 text-muted">
          It is not held against your places and areas.
        </p>
        <p v-else-if="!eventDetail.findings.length" class="mt-1 text-muted">
          It concerns none of your places or areas.
        </p>
        <ul v-else class="mt-1 flex flex-col gap-1">
          <li v-for="f in eventDetail.findings" :key="f.id" class="rounded border border-border bg-surface px-2 py-1">
            <span class="font-medium text-surface-foreground">{{ f.asset.name }}</span> · {{ LEVEL_WORDS[f.level] }}
            <p class="text-muted">{{ reach(f, 'your place') }}</p>
          </li>
        </ul>
      </section>
      <section v-else-if="assetDetail" data-testid="map-detail">
        <h3 class="text-sm font-semibold text-surface-foreground">{{ assetDetail.asset.name }}</h3>
        <p class="text-muted">
          {{ assetDetail.asset.matched?.label || assetDetail.asset.country
          }}<template v-if="assetDetail.asset.lat !== null">
            · {{ assetDetail.asset.lat.toFixed(4) }}, {{ assetDetail.asset.lon?.toFixed(4) }}</template
          >
        </p>
        <p v-if="assetDetail.asset.not_watched" class="mt-1 text-muted">
          Not watched: {{ assetDetail.asset.not_watched }}.
        </p>
        <p v-else-if="!assetDetail.findings.length" class="mt-1 text-muted">No event concerns it now.</p>
        <ul v-else class="mt-1 flex flex-col gap-1">
          <li v-for="f in assetDetail.findings" :key="f.id" class="rounded border border-border bg-surface px-2 py-1">
            <button
              v-if="drawn(f.subject.id)"
              type="button"
              class="text-left font-medium text-primary underline"
              @click="choose('event', f.subject.id)"
            >
              {{ f.subject.label }}
            </button>
            <template v-else>
              <span class="font-medium text-surface-foreground">{{ f.subject.label }}</span>
              <span class="text-muted"> · its source gives no point: not on the map</span>
            </template>
            <p class="text-muted">{{ LEVEL_WORDS[f.level] }}<template v-if="f.distance_km !== null"> · about {{ f.distance_km }} km</template></p>
          </li>
        </ul>
      </section>
      <p v-else class="text-muted" data-testid="map-nothing-chosen">Choose a place or an event on the map.</p>

      <section>
        <h3 class="font-semibold text-surface-foreground">Yours</h3>
        <p v-if="held && !places.length && !areas.length" class="text-muted" data-testid="map-empty">
          You have recorded no place and no area.
          <button type="button" class="text-primary underline" @click="emit('go-view', 'assets')">Record one</button>
        </p>
        <ul class="flex flex-col gap-0.5">
          <li v-for="p in drawnPlaces" :key="p.asset.id">
            <button type="button" class="text-left underline" :data-testid="`map-list-${p.asset.id}`" @click="choose('asset', String(p.asset.id))">
              {{ p.asset.name }}
            </button>
          </li>
          <li v-for="a in areas" :key="a.id" :data-testid="`map-area-${a.id}`">
            <button type="button" class="text-left underline" @click="choose('asset', String(a.id))">{{ a.name }}</button>
            <span class="text-muted"> · a whole country{{ a.outline ? '' : ', with no outline here' }}</span>
          </li>
          <li v-for="a in unplaced" :key="a.id" class="text-muted" :data-testid="`map-unplaced-${a.id}`">
            {{ a.name }} · {{ a.matched?.label || a.country }}: no coordinates, so it is not on the map
          </li>
        </ul>
      </section>
      <section class="text-muted" data-testid="map-legend">
        <h3 class="font-semibold text-surface-foreground">What is drawn</h3>
        <ul class="flex flex-col gap-0.5">
          <li>● a place of yours, with its {{ watchKm }} km circle</li>
          <li>◆ red: an event that concerns a place or an area of yours</li>
          <li>◆ grey: an event that concerns none of yours</li>
          <li>◆ pale: its source says it is over, so it is held against nothing</li>
          <li>a line: an event near a place</li>
          <li>a country in blue: an area you watch; in red: a source names it</li>
        </ul>
      </section>
    </aside>
  </div>
</template>
