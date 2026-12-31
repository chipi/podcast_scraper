<script setup lang="ts">
/**
 * The asset inventory: what an installation records as its own, and the findings that the
 * catalogues' own statements give for it. Nothing is matched by a guess: an asset means a
 * catalogue entry by its identifier, or because a person picked it here.
 */
import { computed, onMounted, ref } from 'vue'

import {
  addAsset,
  fetchFindings,
  importAssets,
  matchAsset,
  removeAsset,
  setFindingStatus,
  type Asset,
  type FileRead,
  type Finding,
  type FindingLevel,
  type Findings,
  type FindingStatus,
} from '../../api/assetsApi'
import { findKnowledge, type KnowledgeFound } from '../../api/knowledgeApi'
import { reach } from '../../utils/findingWords'

const held = ref<Findings | null>(null)
const error = ref<string | null>(null)
const busy = ref(false)
const BLANK = { kind: 'software' as 'software' | 'site' | 'area', name: '', version: '', cpe: '', note: '', country: '', lat: '', lon: '' }
const draft = ref({ ...BLANK })
const file = ref<{ text: string; name: string; read: FileRead } | null>(null)
/** The asset an entry is being picked for, with what the search found. */
const picking = ref<{ asset: Asset; q: string; found: KnowledgeFound[] } | null>(null)

const LEVELS: { id: FindingLevel; title: string; hint: string }[] = [
  {
    id: 'affected_by_version',
    title: 'Affected by version',
    hint: 'Your version is inside a range that a source states as affected.',
  },
  {
    id: 'version_unknown',
    title: 'Version unknown',
    hint: 'No version is recorded for the asset, so every known vulnerability of the product is listed.',
  },
  {
    id: 'versions_not_stated',
    title: 'Versions not stated',
    hint: 'A source states that the product has it, and not in which versions.',
  },
  {
    id: 'check_by_hand',
    title: 'Check by hand',
    hint: 'A version is written in a form that is not put in order by a guess. Compare it yourself.',
  },
  {
    id: 'near_stated_point',
    title: 'Near the point a source gives',
    hint: 'The source of the event gives a point, and your place is near it. No source says how far the event reached.',
  },
  {
    id: 'point_in_area',
    title: 'A point inside an area you watch',
    hint: 'The source of the event names no country and gives a point. The point lies inside the outline of a country you watch.',
  },
  {
    id: 'in_named_country',
    title: 'In a country a source names',
    hint: 'The source of the event names the country of your place or area. It does not say which part of it.',
  },
]
const STATUSES: { id: FindingStatus; label: string }[] = [
  { id: 'affected', label: 'Affected' },
  { id: 'under_investigation', label: 'Looking into it' },
  { id: 'fixed', label: 'Fixed' },
  { id: 'not_affected', label: 'Not affected' },
]

const groups = computed(() =>
  LEVELS.map((l) => ({ ...l, rows: (held.value?.findings ?? []).filter((f) => f.level === l.id) })).filter(
    (g) => g.rows.length,
  ),
)
const notWatched = computed(() => (held.value?.assets ?? []).filter((a) => a.not_watched).length)

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** Who states it, each with its release. */
function said(sources: { dataset: string; version: string; released_at: string | null }[]): string {
  return sources
    .map((s) => `${s.dataset}, ${s.version}${s.released_at ? ` (${s.released_at})` : ''}`)
    .join('; ')
}

/**
 * A stated range in words, with the condition it is stated under: "before 5.15.16",
 * "exactly 2019.4 hotfix5", "every version (only with Microsoft Windows)", "no version stated".
 */
function range(r: Record<string, string>): string {
  const bounds = [
    r.from && `from ${r.from}`,
    r.from_excluding && `after ${r.from_excluding}`,
    r.to && `up to ${r.to}`,
    r.to_excluding && `before ${r.to_excluding}`,
  ].filter(Boolean)
  const what = r.listed
    ? `${r.exact}, which the source lists itself`
    : r.any
    ? 'every version'
    : r.unstated
      ? 'no version stated'
      : r.exact
        ? `exactly ${[r.exact, r.update].filter(Boolean).join(' ')}`
        : bounds.join(', ')
  const only = [
    // An update beside anything but one exact version limits it: "every version, with sp2".
    !r.exact && r.update && `with ${r.update}`,
    r.only_for && `only for ${r.only_for}`,
    r.only_with && `only with ${r.only_with}`,
  ].filter(Boolean)
  return only.length ? `${what} (${only.join('; ')})` : what
}

/** What the versions beside it are: the fix for this asset, or only where the stated ranges end. */
function ends(f: Finding): string {
  return f.level === 'affected_by_version' ? 'First version not affected:' : 'The stated ranges end before:'
}

/** The answer in words, with its reason: "Not affected: HTTP/2 is off". */
function answered(f: Finding): string {
  const label = STATUSES.find((s) => s.id === f.status?.status)?.label ?? ''
  return f.status?.justification ? `${label}: ${f.status.justification}` : label
}

async function load(): Promise<void> {
  try {
    const got = await fetchFindings()
    if (!Array.isArray(got?.assets) || !Array.isArray(got.findings)) throw new Error('The inventory could not be read.')
    held.value = got
    error.value = null
  } catch (e) {
    error.value = message(e)
  }
}

/** Do one change, then read the inventory and its findings again. */
async function change(what: () => Promise<unknown>): Promise<boolean> {
  if (busy.value) return false
  busy.value = true
  try {
    await what()
    await load()
    return error.value === null
  } catch (e) {
    error.value = message(e)
    return false
  } finally {
    busy.value = false
  }
}

const NAME_HINT = {
  software: 'Name, such as Apache ActiveMQ',
  site: 'Name, such as Home or Plant in Van',
  area: 'Name, if another than the country',
}

/** A place as it is shown: its country, with its coordinates when it has them. */
function where(a: Asset): string {
  const country = a.matched?.label || a.country
  return a.lat === null || a.lon === null ? country : `${country} (${a.lat.toFixed(4)}, ${a.lon.toFixed(4)})`
}

async function add(): Promise<void> {
  const d = draft.value
  const number = (text: string) => (text.trim() === '' ? null : Number(text))
  if (d.kind === 'site' && [d.lat, d.lon].some((text) => text.trim() !== '' && !Number.isFinite(Number(text)))) {
    // Sent as they are they would arrive as nothing, and the place be recorded without them.
    error.value = 'A latitude and a longitude are numbers, such as 52.52 and 13.405.'
    return
  }
  const asset =
    d.kind === 'site'
      ? { kind: d.kind, name: d.name, note: d.note, country: d.country, lat: number(d.lat), lon: number(d.lon) }
      : d.kind === 'area'
        ? { kind: d.kind, name: d.name || d.country, note: d.note, country: d.country }
        : { kind: d.kind, name: d.name, version: d.version, cpe: d.cpe, note: d.note }
  let added = false
  await change(async () => {
    await addAsset(asset)
    added = true
  })
  // Added, even when reading the inventory again failed: a second press must not add it twice.
  if (added) draft.value = { ...BLANK, kind: d.kind }
}

async function chosen(event: Event): Promise<void> {
  const input = event.target as HTMLInputElement
  const picked = input.files?.[0]
  if (!picked) return
  try {
    const text = await picked.text()
    file.value = { text, name: picked.name, read: await importAssets(text, false) }
    error.value = null
  } catch (e) {
    file.value = null
    error.value = message(e)
  }
  input.value = ''
}

async function addFile(): Promise<void> {
  const taken = file.value
  if (taken && (await change(() => importAssets(taken.text, true)))) file.value = null
}

async function look(): Promise<void> {
  const at = picking.value
  if (!at || at.q.trim().length < 2) return
  try {
    at.found = (await findKnowledge(at.q.trim(), 8, 'product')).entities ?? []
  } catch (e) {
    error.value = message(e)
  }
}

async function pick(entityId: string | null, asset: Asset): Promise<void> {
  if (await change(() => matchAsset(asset.id, entityId))) picking.value = null
}

/** The finding whose "not affected" is being given its reason. */
const reason = ref<{ id: string; text: string } | null>(null)

async function setStatus(f: Finding, status: FindingStatus | null): Promise<void> {
  if (status === 'not_affected') {
    // VEX asks a reason of "not affected": the person's own words are one.
    reason.value = { id: f.id, text: f.status?.justification ?? '' }
    return
  }
  reason.value = null
  await change(() => setFindingStatus(f.asset.id, f.subject.id, status))
}

async function notAffected(f: Finding): Promise<void> {
  const why = reason.value?.text.trim() ?? ''
  if (!why) return
  if (await change(() => setFindingStatus(f.asset.id, f.subject.id, 'not_affected', why))) reason.value = null
}

onMounted(() => void load())
</script>

<template>
  <div class="flex min-h-0 flex-1 gap-4 text-sm" data-testid="assets-view" :aria-busy="busy">
    <div class="flex w-96 shrink-0 flex-col gap-3 overflow-y-auto">
      <h2 class="font-semibold text-surface-foreground">My assets</h2>
      <p class="text-xs text-muted">
        What you run, and the places that are yours. It stays in this installation. An asset is watched when it carries a product identifier that
        a loaded catalogue lists, or when you pick the catalogue entry it means.
      </p>
      <form class="flex flex-col gap-1" data-testid="asset-form" @submit.prevent="add()">
        <div class="flex gap-3 text-xs" role="radiogroup" aria-label="Kind of asset">
          <label class="flex items-center gap-1">
            <input v-model="draft.kind" type="radio" value="software" data-testid="asset-kind-software">
            Software
          </label>
          <label class="flex items-center gap-1">
            <input v-model="draft.kind" type="radio" value="site" data-testid="asset-kind-site">
            Place
          </label>
          <label class="flex items-center gap-1">
            <input v-model="draft.kind" type="radio" value="area" data-testid="asset-kind-area">
            Area
          </label>
        </div>
        <input
          v-model="draft.name"
          class="h-7 rounded border border-border bg-surface px-2"
          :placeholder="NAME_HINT[draft.kind]"
          aria-label="Asset name"
          data-testid="asset-name"
        >
        <div v-if="draft.kind === 'area'" class="flex flex-col gap-1">
          <input
            v-model="draft.country"
            class="h-7 rounded border border-border bg-surface px-2"
            placeholder="Country, such as Netherlands"
            aria-label="Country to watch"
            data-testid="asset-area-country"
          >
          <p class="text-xs text-muted">
            A whole country. An event concerns it when its source names the country, or gives a point inside
            the country's outline.
          </p>
        </div>
        <div v-if="draft.kind === 'site'" class="flex gap-1">
          <input
            v-model="draft.country"
            class="h-7 min-w-0 flex-1 rounded border border-border bg-surface px-2"
            placeholder="Country"
            aria-label="Country"
            data-testid="asset-country"
          >
          <input
            v-model="draft.lat"
            class="h-7 w-24 rounded border border-border bg-surface px-2"
            placeholder="Latitude"
            aria-label="Latitude, if you have it"
            inputmode="decimal"
            data-testid="asset-lat"
          >
          <input
            v-model="draft.lon"
            class="h-7 w-24 rounded border border-border bg-surface px-2"
            placeholder="Longitude"
            aria-label="Longitude, if you have it"
            inputmode="decimal"
            data-testid="asset-lon"
          >
        </div>
        <p v-if="draft.kind === 'site'" class="text-xs text-muted">
          Nothing looks an address up: what you record stays here. With coordinates, an event near the place is
          found whatever country its source names.
        </p>
        <div v-if="draft.kind === 'software'" class="flex gap-1">
          <input
            v-model="draft.version"
            class="h-7 w-28 rounded border border-border bg-surface px-2"
            placeholder="Version"
            aria-label="Version"
            data-testid="asset-version"
          >
          <input
            v-model="draft.cpe"
            class="h-7 min-w-0 flex-1 rounded border border-border bg-surface px-2"
            placeholder="Identifier, if you have it: cpe:2.3:a:vendor:product or pkg:type/name"
            aria-label="Product identifier"
            data-testid="asset-cpe"
          >
        </div>
        <button
          type="submit"
          class="self-start rounded border border-border px-2 py-1 hover:bg-overlay"
          :disabled="busy || !(draft.name.trim() || (draft.kind === 'area' && draft.country.trim()))"
          data-testid="asset-add"
        >
          Add
        </button>
      </form>
      <div class="flex flex-col gap-1 text-xs">
        <label class="text-muted">
          Or from a file (a table with a "name" column, or a CycloneDX SBOM):
          <input type="file" accept=".csv,.json,.txt" class="mt-1 block" data-testid="asset-file" @change="chosen">
        </label>
        <p v-if="file" data-testid="asset-file-read">
          {{ file.name }}: {{ file.read.read }} assets, {{ file.read.added }} new,
          {{ file.read.there_already }} there already.
          <button
            type="button"
            class="rounded border border-border px-2 py-0.5 hover:bg-overlay"
            :disabled="busy || !file.read.added"
            data-testid="asset-file-add"
            @click="addFile()"
          >
            Add the {{ file.read.added }} new
          </button>
        </p>
      </div>
      <p v-if="error" class="rounded border border-danger p-2 text-xs text-danger" role="alert">{{ error }}</p>
      <p v-if="held" class="text-xs text-muted" data-testid="assets-count">
        {{ held.assets.length }} assets, {{ notWatched }} not watched
      </p>
      <ul v-if="held" class="flex flex-col gap-1">
        <li
          v-for="a in held.assets"
          :key="a.id"
          class="rounded border border-border bg-surface px-3 py-2"
          :data-testid="`asset-${a.id}`"
        >
          <p>
            <span class="font-medium text-surface-foreground">{{ a.name }}</span>
            {{ a.kind === 'software' ? a.version : `· ${where(a)}` }}
            <button
              type="button"
              class="float-right text-xs text-muted underline"
              :disabled="busy"
              :aria-label="`Remove ${a.name} ${a.version}`"
              @click="change(() => removeAsset(a.id))"
            >
              remove
            </button>
          </p>
          <p v-if="a.kind === 'area'" class="text-xs text-muted" :data-testid="`asset-place-${a.id}`">
            <template v-if="a.not_watched">Not watched: {{ a.not_watched }}.</template>
            <template v-else-if="a.outline">
              A whole country: watched by its name and by points inside its outline.
            </template>
            <template v-else>
              A whole country: watched by its name only. No outline of it is kept here.
            </template>
          </p>
          <p v-else-if="a.kind === 'site'" class="text-xs text-muted" :data-testid="`asset-place-${a.id}`">
            <template v-if="a.not_watched">Not watched: {{ a.not_watched }}.</template>
            <template v-else>
              Watched by its country{{ a.lat === null ? '' : ' and by where it is' }}.
            </template>
          </p>
          <p v-else-if="a.matched" class="text-xs text-muted">
            Watched as {{ a.matched.label }}
            ({{ a.matched.how === 'picked' ? 'picked' : 'by its identifier'
            }})<template v-if="a.also_matched?.length">, and as {{ a.also_matched.join(', ') }}</template>
            <button
              v-if="a.matched.how === 'picked'"
              type="button"
              class="underline"
              :disabled="busy"
              @click="pick(null, a)"
            >
              undo
            </button>
          </p>
          <p v-else class="text-xs text-muted">
            Not watched: {{ a.not_watched }}.
            <button
              type="button"
              class="text-primary underline"
              :data-testid="`asset-pick-${a.id}`"
              @click="picking = { asset: a, q: a.name, found: [] }"
            >
              Pick its entry
            </button>
          </p>
          <div v-if="picking?.asset.id === a.id" class="mt-1 flex flex-col gap-1 text-xs" data-testid="asset-picker">
            <form class="flex gap-1" @submit.prevent="look()">
              <input
                v-model="picking.q"
                class="h-7 min-w-0 flex-1 rounded border border-border bg-surface px-2"
                aria-label="Find the catalogue entry"
                data-testid="asset-picker-q"
              >
              <button type="submit" class="rounded border border-border px-2 hover:bg-overlay">Find</button>
            </form>
            <button
              v-for="e in picking.found"
              :key="e.id"
              type="button"
              class="rounded border border-border px-2 py-1 text-left hover:bg-overlay"
              :data-testid="`asset-entry-${e.id}`"
              @click="pick(e.id, a)"
            >
              {{ e.label }} <span class="text-muted">· {{ e.datasets.join(', ') }}</span>
            </button>
          </div>
        </li>
      </ul>
    </div>

    <div class="min-w-0 flex-1 overflow-y-auto" data-testid="findings">
      <h2 class="font-semibold text-surface-foreground">What concerns them</h2>
      <p v-if="held" class="text-xs text-muted" data-testid="findings-count">
        {{ held.findings.length }} findings, {{ held.open }} open.
        <template v-if="held.not_affected_by_version">
          {{ held.not_affected_by_version }} known vulnerabilities of your products do not reach your versions.
        </template>
      </p>
      <p v-if="held?.over" class="text-xs text-muted" data-testid="findings-over">
        {{ held.over }} more {{ held.over === 1 ? 'event' : 'events' }} in the countries of your places, or near
        them, no longer {{ held.over === 1 ? 'matters' : 'matter' }} by what their sources say.
      </p>
      <p v-if="held && !held.findings.length" class="mt-2 text-muted" data-testid="findings-none">
        No catalogue that is loaded states anything of the assets that are watched. That says nothing of the ones
        that are not.
      </p>
      <section v-for="g in groups" :key="g.id" class="mt-3" :data-testid="`findings-${g.id}`">
        <h3 class="text-xs font-semibold text-surface-foreground">{{ g.title }} ({{ g.rows.length }})</h3>
        <p class="text-xs text-muted">{{ g.hint }}</p>
        <ul class="mt-1 divide-y divide-border rounded border border-border bg-surface">
          <li v-for="f in g.rows" :key="f.id" class="px-3 py-2" :data-testid="`finding-${f.id}`">
            <p>
              <strong class="text-surface-foreground">{{ `${f.asset.name} ${f.asset.version}`.trim() }}</strong>
              <span class="text-muted"> · </span>
              <a
                v-if="f.subject.url"
                :href="f.subject.url"
                target="_blank"
                rel="noopener noreferrer"
                class="text-primary underline"
                >{{ f.subject.number || f.subject.label }}</a
              >
              <template v-else>{{ f.subject.number || f.subject.label }}</template>
              <span v-if="f.subject.number" class="text-muted"> {{ f.subject.label }}</span>
            </p>
            <p v-if="f.country_named !== null" class="text-xs" data-testid="finding-reach">
              {{ reach(f, 'your place') }}
            </p>
            <p class="text-xs text-muted">
              <template v-if="f.subject.known_on">{{ f.subject.known_as }} {{ f.subject.known_on }}</template>
              <template v-if="f.stated_versions.length">
                <template v-if="f.subject.known_on"> · </template>stated as affected: {{ f.stated_versions.map(range).join('; ')
                }}<template v-if="f.more_versions"> and {{ f.more_versions }} more</template>
              </template>
            </p>
            <p v-if="f.only_with.length" class="text-xs" data-testid="finding-only-with">
              <span class="font-medium text-surface-foreground">The source states this only together with:</span>
              {{ f.only_with.join(', ') }}
            </p>
            <p v-if="f.only_for.length" class="text-xs" data-testid="finding-only-for">
              <span class="font-medium text-surface-foreground">The source states this only for:</span>
              {{ f.only_for.join(', ') }}
            </p>
            <p v-if="f.conditions_vary" class="text-xs" data-testid="finding-conditions-vary">
              The source states this under conditions that differ from range to range: see the ranges above.
            </p>
            <p v-if="f.truncated" class="text-xs" data-testid="finding-truncated">
              The source states more ranges than are kept here: compare your version with the source itself.
            </p>
            <p v-if="f.fixed_in.length" class="text-xs" data-testid="finding-fixed-in">
              <span class="font-medium text-surface-foreground">{{ ends(f) }}</span>
              {{ f.fixed_in.join(', ') }}
            </p>
            <p v-if="f.subject.action" class="text-xs">
              <span class="font-medium text-surface-foreground">What its source says to do:</span>
              {{ f.subject.action }}
            </p>
            <ol class="mt-1 text-xs text-muted" data-testid="finding-path">
              <li v-for="(p, i) in f.path" :key="i">
                {{ i + 1 }}. {{ p.from }} {{ p.relationship }} {{ p.to }} <span>({{ said(p.sources) }})</span>
              </li>
            </ol>
            <p class="mt-1 flex flex-wrap items-center gap-1 text-xs" data-testid="finding-status">
              <span v-if="f.status" class="font-medium text-surface-foreground"
                >{{ answered(f) }} <span class="font-normal text-muted">({{ f.status.by }})</span></span
              >
              <button
                v-for="s in STATUSES"
                :key="s.id"
                type="button"
                class="rounded border border-border px-2 py-0.5 hover:bg-overlay"
                :class="f.status?.status === s.id ? 'bg-elevated' : ''"
                :disabled="busy"
                :data-testid="`finding-${s.id}`"
                @click="setStatus(f, s.id)"
              >
                {{ s.label }}
              </button>
              <button
                v-if="f.status"
                type="button"
                class="underline"
                :disabled="busy"
                data-testid="finding-clear"
                @click="setStatus(f, null)"
              >
                take back
              </button>
            </p>
            <form
              v-if="reason?.id === f.id"
              class="mt-1 flex gap-1 text-xs"
              data-testid="finding-reason"
              @submit.prevent="notAffected(f)"
            >
              <input
                v-model="reason.text"
                class="h-7 min-w-0 flex-1 rounded border border-border bg-surface px-2"
                placeholder="Why is it not affected?"
                aria-label="Why it is not affected"
              >
              <button
                type="submit"
                class="rounded border border-border px-2 hover:bg-overlay"
                :disabled="busy || !reason.text.trim()"
              >
                Save
              </button>
            </form>
          </li>
        </ul>
      </section>
      <p v-if="groups.length" class="mt-2 text-xs text-muted">
        A finding says what a source states of a product in the version you recorded. It does not say that you were
        attacked.
      </p>
    </div>
  </div>
</template>
