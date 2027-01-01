<script setup lang="ts">
/** Something happens, an attack or a shortage: who is at risk by it, in their own words, and what could it do to them. */
import { computed, onActivated, onMounted, ref } from 'vue'

import { fetchFindings, type Finding, type Findings } from '../../api/assetsApi'
import { LEVEL_WORDS, reach } from '../../utils/findingWords'

import {
  fetchAttack,
  fetchAttacks,
  type Attack,
  type AtRisk,
  type AttackRow,
} from '../../api/attacksApi'
import { useKnowledgeStore } from '../../stores/knowledge'
import { StaleGeneration } from '../../utils/staleGeneration'
import { web } from '../../utils/webLink'
import { shownProperties } from '../../knowledge/properties'

const emit = defineEmits<{ 'go-graph': [id: string]; 'go-view': [id: string] }>()

const PAGE = 50
const knowledge = useKnowledgeStore()
const q = ref('')
const touching = ref(true)
/** A day to read the catalogues as of; empty for now. */
const asOf = ref('')
/** The last day there is anything to read as of. */
const today = new Date().toISOString().slice(0, 10)
const rows = ref<AttackRow[]>([])
const total = ref(0)
const loading = ref(false)
const error = ref<string | null>(null)
const chosen = ref<string | null>(null)
const attack = ref<Attack | null>(null)
const opening = ref(false)
const busy = ref(false)
const lists = new StaleGeneration()
const details = new StaleGeneration()

/** Another day: the list is read again, and the event that is open when the list still has it. */
/** The person has not asked for anything yet: only then may the page choose a list itself. */
let untouched = true

function onDay(): void {
  untouched = false
  // The inventory is as it is now, so its own list is not offered beside a past day.
  mineOnly.value = false
  void load(false, true)
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** The asset inventory held against the catalogues, as it is now; null when it cannot be read. */
const inventory = ref<Findings | null>(null)
/** Show only the events that concern an asset of the inventory. */
const mineOnly = ref(false)

const LEVEL = LEVEL_WORDS
const ANSWER: Record<string, string> = {
  affected: 'affected',
  under_investigation: 'looking into it',
  fixed: 'fixed',
  not_affected: 'not affected',
}

/** What an asset is watched as: a catalogue entry, or for a place its country. */
function watchedAs(f: Finding): string {
  if (f.country_named !== null) return `Watched by its country, ${f.matched.label}`
  return `Watched as ${f.matched.label} (${f.matched.how === 'picked' ? 'picked' : 'by its identifier'})`
}

async function readInventory(): Promise<void> {
  try {
    const got = await fetchFindings()
    // Read only when it is an inventory: anything else must not take the event page down.
    const whole = Array.isArray(got?.assets) && Array.isArray(got.findings)
    inventory.value = whole ? { ...got, outside: got.outside ?? [], reached_by: got.reached_by ?? [] } : null
  } catch {
    // The inventory is a feature of its own: without it this page says what it always said.
    inventory.value = null
  }
  if (mineOnly.value && !inventory.value?.assets.length) {
    // Nothing of mine is left to show events for: back to the catalogue's list, whose switch
    // would otherwise be hidden with the list still narrowed.
    mineOnly.value = false
    void load()
  }
}

/**
 * The findings of my assets, by the event each concerns: the event or condition a finding is
 * about, and every event that a catalogue says goes through that.
 */
const mineBy = computed(() => {
  const by = new Map<string, Finding[]>()
  const add = (id: string, found: Finding[]) => {
    // An event stated of what leaves all my assets outside concerns none of them.
    if (found.length) by.set(id, [...new Set([...(by.get(id) ?? []), ...found])])
  }
  for (const f of inventory.value?.findings ?? []) add(f.subject.id, [f])
  for (const r of inventory.value?.reached_by ?? []) {
    add(r.id, (inventory.value?.findings ?? []).filter((f) => f.subject.id === r.through))
  }
  return by
})

/** The events that concern my assets, the latest first, in the shape of the list's rows. */
const mineRows = computed<AttackRow[]>(() => {
  const wanted = q.value.trim().toLowerCase()
  const direct = (inventory.value?.findings ?? []).map((f) => f.subject)
  const through = inventory.value?.reached_by ?? []
  const events = new Map([...through, ...direct].map((e) => [e.id, e]))
  return [...events.values()]
    .filter((e) => mineBy.value.has(e.id))
    .map((e) => ({
      id: e.id,
      label: e.label,
      entity_type: e.entity_type,
      number: e.number,
      known_on: e.known_on,
      struck: [...new Set((mineBy.value.get(e.id) ?? []).map((f) => f.matched.label))],
      at_risk: 0,
      maybe: 0,
    }))
    .filter((r) => !wanted || `${r.label} ${r.number ?? ''} ${r.struck.join(' ')}`.toLowerCase().includes(wanted))
    .sort((a, b) => b.known_on.localeCompare(a.known_on) || a.label.localeCompare(b.label))
})
const shown = computed(() => (mineOnly.value ? mineRows.value : rows.value))

/** What of the inventory the open event concerns: by itself, or through what it bears on. */
const concerned = computed(() => {
  const of = attack.value
  const mine = inventory.value
  // The inventory is as it is now: beside a past day it would mix two times.
  if (!of || !mine || of.as_of) return null
  // What a catalogue states this event of, in its own word: "targets" a vulnerability.
  const via = new Map(mine.reached_by.filter((r) => r.id === of.id).map((r) => [r.through, r]))
  const ids = new Set([of.id, ...via.keys()])
  const findings = mine.findings.filter((f) => ids.has(f.subject.id))
  // An asset is "not reached" only when nothing of this event reaches it, and is named once.
  const reached = new Set(findings.map((f) => f.asset.id))
  const outside = mine.outside.filter((o) => {
    if (!ids.has(o.subject_id) || reached.has(o.asset.id)) return false
    reached.add(o.asset.id)
    return true
  })
  return {
    via,
    findings,
    outside,
    assets: mine.assets.length,
    notWatched: mine.assets.filter((a) => a.not_watched).length,
  }
})

function find(): void {
  untouched = false
  // My own events are filtered as the words are typed: only the catalogue's list is asked for.
  if (!mineOnly.value) void load()
}

function onTouching(): void {
  untouched = false
  void load()
}

function onMine(): void {
  untouched = false
  if (!mineOnly.value) return void load()
  const first = mineRows.value[0]
  if (first && !mineRows.value.some((r) => r.id === chosen.value)) void open(first.id)
}

async function load(more = false, again = false): Promise<void> {
  const seq = lists.bump()
  loading.value = true
  error.value = null
  try {
    const got = await fetchAttacks({
      q: q.value.trim(),
      touching: touching.value,
      limit: PAGE,
      offset: more ? rows.value.length : 0,
      asOf: asOf.value,
    })
    if (lists.isStale(seq)) return
    rows.value = more ? [...rows.value, ...got.attacks] : got.attacks
    total.value = got.total
    // While my own events are listed, the catalogue's list does not decide which one is open.
    if (mineOnly.value) return
    if (!more && !rows.value.some((r) => r.id === chosen.value)) {
      const first = rows.value[0]
      if (first) void open(first.id)
      else {
        details.bump()
        chosen.value = null
        attack.value = null
        // An event that was being opened is no longer waited for.
        opening.value = false
      }
    } else if (again && chosen.value) {
      // Decided on the list that just came in, never on one that an earlier answer left.
      void open(chosen.value)
    }
  } catch (e) {
    if (!lists.isStale(seq)) error.value = message(e)
  } finally {
    if (!lists.isStale(seq)) loading.value = false
  }
}

async function open(id: string): Promise<void> {
  const seq = details.bump()
  chosen.value = id
  opening.value = true
  error.value = null
  try {
    const got = await fetchAttack(id, asOf.value)
    if (!details.isStale(seq)) attack.value = got
  } catch (e) {
    if (!details.isStale(seq)) {
      attack.value = null
      error.value = message(e)
    }
  } finally {
    if (!details.isStale(seq)) opening.value = false
  }
}

async function connections(): Promise<void> {
  if (busy.value || !attack.value) return
  busy.value = true
  const id = attack.value.id
  try {
    if (!knowledge.available) await knowledge.hydrate()
    if (await knowledge.follow(id)) {
      await drawDerived(attack.value)
      emit('go-graph', id)
    } else error.value = knowledge.error ?? 'The connections could not be read.'
  } finally {
    busy.value = false
  }
}

/** How many of those potentially affected the graph opens beside the event. */
const MOST_DERIVED = 6

/**
 * Draws what the rule derived as lines of their own: from the event to each one potentially
 * affected that a catalogue states, with the level and the path in words. The graph's reference
 * layer works the rule out; this page only asks for it, and then opens each of those it leads to.
 */
async function drawDerived(of: Attack): Promise<void> {
  if (!(await knowledge.open(of.id, { add: true, derived: MOST_DERIVED }))) {
    // The graph opens with what is stated; that the rule's lines are missing is said here.
    error.value = `Those potentially affected could not be drawn: ${knowledge.error ?? 'the graph did not answer'}.`
    return
  }
  const found = [...knowledge.edges.values()].filter((e) => e.derived && e.from === of.id)
  for (const e of found) await knowledge.open(e.to, { add: true })
  knowledge.focusId = of.id
}

const GROUPS: { id: string; title: string; hint: string; has: (r: AtRisk) => boolean }[] = [
  {
    id: 'dependent',
    title: 'Depend on it',
    hint: 'A source states that they use or need exactly this.',
    has: (r) => r.level === 'dependent',
  },
  {
    id: 'provider',
    title: 'Depend on its provider',
    hint: 'A source states that they depend on who provides it. It may be another of its offerings.',
    has: (r) => r.level === 'provider',
  },
  {
    id: 'kind',
    title: 'Depend on this kind of offering',
    hint: 'A source states that they depend on such an offering, not whose. It may be another provider’s.',
    has: (r) => r.level === 'kind',
  },
]
const groups = computed(() =>
  GROUPS.map((g) => ({ ...g, rows: (attack.value?.at_risk ?? []).filter(g.has) })).filter(
    (g) => g.rows.length,
  ),
)

/** Who states it, each with its release: "Catalogue, version 3 (2026-12-30)". */
function said(sources: { dataset: string; version: string; released_at: string | null }[]): string {
  return sources
    .map((s) => `${s.dataset}, version ${s.version}${s.released_at ? ` (${s.released_at})` : ''}`)
    .join('; ')
}

function text(key: string): string {
  const v = attack.value?.props[key]
  return typeof v === 'string' ? v : ''
}

/** What its sources say of it, by the properties its type declares. What the page says in a place
 * of its own is left out here. */
const SAID_ELSEWHERE = ['number', 'url', 'description', 'action', 'known_on', 'steps']
const facts = computed(() => {
  const of = attack.value
  if (!of) return []
  // The day the page is headed by is not said a second time.
  return shownProperties(knowledge.propertiesOf(of.entity_type), of.props, SAID_ELSEWHERE).filter(
    (f) => f.label.toLowerCase() !== of.known_as,
  )
})

/** What else is stated of it, each with what its sources say of the relationship itself. */
const alsoStated = computed(() =>
  (attack.value?.stated ?? []).map((group) => ({
    ...group,
    entities: group.entities.map((e) => ({
      ...e,
      facts: shownProperties(knowledge.propertiesOf(group.type), e.props),
    })),
  })),
)

const steps = computed(() => {
  const v = attack.value?.props.steps
  return Array.isArray(v) ? v.map(String).slice(0, 25) : []
})

/** How long before or after the attack the words were written: old words may no longer hold. */
function age(written: string): string {
  const from = Date.parse(written)
  const known = attack.value?.known_on ?? ''
  const to = Date.parse(known.length === 7 ? `${known}-15` : known)
  if (Number.isNaN(from) || Number.isNaN(to)) return ''
  const months = Math.round(Math.abs(to - from) / 2_629_800_000)
  const side = to >= from ? 'before' : 'after'
  // The day is what its source gives: when it became known, was listed, or was last seen.
  const then = { 'listed on': 'it was listed', 'last seen': 'it was last seen' }[attack.value?.known_as ?? '']
  const what = then ?? 'it became known'
  if (months < 1) return `written days ${side} ${what}`
  const many = months < 24 ? months : Math.round(months / 12)
  const unit = months < 24 ? 'month' : 'year'
  return `written ${many} ${unit}${many === 1 ? '' : 's'} ${side} ${what}`
}

function count(r: AttackRow): string {
  return [
    r.at_risk && `${r.at_risk} at risk`,
    r.maybe && `${r.maybe} maybe`,
  ]
    .filter(Boolean)
    .join(', ')
}

function brief(list: string[], most = 8): string {
  const rest = list.length - most
  return list.slice(0, most).join(', ') + (rest > 0 ? ` and ${rest} more` : '')
}

let mounted = false
onActivated(() => {
  // Back on this page after the inventory may have changed on another.
  if (mounted) void readInventory()
  mounted = true
})

onMounted(() => {
  void Promise.all([load(), readInventory()]).then(() => {
    // No source names anybody at risk, and events concern my own assets: open on those,
    // not on an empty list.
    if (untouched && !error.value && !rows.value.length && mineRows.value.length) {
      mineOnly.value = true
      const first = mineRows.value[0]
      if (first) void open(first.id)
    }
  })
  // The names of the kinds come with the declared types.
  if (!Object.keys(knowledge.kinds).length) void knowledge.hydrate()
})
</script>

<template>
  <div class="flex min-h-0 flex-1 gap-4" data-testid="attacks-view">
    <div class="flex w-80 shrink-0 flex-col gap-2 overflow-y-auto pr-1">
      <form class="flex gap-1 text-xs" role="search" @submit.prevent="find()">
        <input
          v-model="q"
          type="search"
          class="min-w-0 flex-1 rounded border border-border bg-surface px-2 py-1 text-surface-foreground"
          placeholder="Attack, shortage, product, number"
          aria-label="Find an event"
          data-testid="attacks-search"
        >
        <button type="submit" class="rounded border border-border px-2 py-1 hover:bg-overlay">Find</button>
      </form>
      <label class="flex items-center gap-2 text-xs text-muted">
        <input v-model="touching" type="checkbox" data-testid="attacks-touching" @change="onTouching()">
        Only where someone may be at risk
      </label>
      <label v-if="inventory?.assets.length && !asOf" class="flex items-center gap-2 text-xs text-muted">
        <input v-model="mineOnly" type="checkbox" data-testid="attacks-mine" @change="onMine()">
        Only what concerns my assets
      </label>
      <label class="flex items-center gap-2 text-xs text-muted">
        As the catalogues stood on
        <input
          v-model="asOf"
          type="date"
          :max="today"
          class="h-7 rounded border border-border bg-surface px-1 text-surface-foreground"
          data-testid="attacks-as-of"
          @change="onDay()"
        >
      </label>
      <p class="text-xs text-muted" aria-live="polite" data-testid="attacks-count">
        <template v-if="mineOnly">{{ shown.length }} events that concern your assets, latest first</template>
        <template v-else>{{ loading ? 'Loading…' : `${total} events, latest first` }}</template>
      </p>
      <ul class="flex flex-col gap-1">
        <li v-for="r in shown" :key="r.id">
          <button
            type="button"
            class="w-full rounded border px-3 py-2 text-left hover:bg-overlay"
            :class="chosen === r.id ? 'border-primary bg-elevated' : 'border-border bg-surface'"
            :aria-current="chosen === r.id ? 'true' : undefined"
            :data-testid="`attack-${r.id}`"
            @click="open(r.id)"
          >
            <span class="block text-sm font-medium text-surface-foreground">{{ r.label }}</span>
            <span class="block text-xs text-muted">{{ [knowledge.kindLabel(r.entity_type), r.known_on, r.number].filter(Boolean).join(' · ') }}</span>
            <span class="block text-xs" :class="r.at_risk ? 'text-danger' : 'text-muted'">{{ count(r) }}</span>
            <span
              v-if="!asOf && mineBy.get(r.id)"
              class="block text-xs font-medium text-danger"
              :data-testid="`attack-mine-${r.id}`"
              >concerns {{ new Set(mineBy.get(r.id)?.map((f) => f.asset.id)).size }} of your assets</span
            >
          </button>
        </li>
      </ul>
      <button
        v-if="!mineOnly && rows.length < total"
        type="button"
        class="rounded border border-border px-3 py-1 text-xs hover:bg-overlay"
        :disabled="loading"
        data-testid="attacks-more"
        @click="load(true)"
      >
        Show more
      </button>
    </div>

    <div class="min-w-0 flex-1 overflow-y-auto" :aria-busy="opening">
      <p v-if="error" class="mb-2 rounded border border-danger p-2 text-xs text-danger" role="alert">{{ error }}</p>
      <article v-if="attack" class="flex max-w-3xl flex-col gap-4 text-sm" data-testid="attack-detail">
        <header>
          <h2 class="text-lg font-semibold text-surface-foreground">{{ attack.label }}</h2>
          <p class="text-xs text-muted">
            {{ knowledge.kindLabel(attack.entity_type) }}<template v-if="attack.known_on"> · {{ attack.known_as }} {{ attack.known_on }}</template>
            <template v-if="attack.by.length"> · done by {{ attack.by.join(', ') }}</template>
            <template v-if="attack.struck.length">
              · {{ attack.core === 'condition' ? 'in' : 'hit' }} {{ brief(attack.struck.map((s) => s.label)) }}</template
            >
          </p>
          <p v-if="attack.as_of" class="mt-1 text-xs font-medium text-surface-foreground" data-testid="attack-as-of">
            As the catalogues stood on {{ attack.as_of }}, with what we held that was published by then. Which
            records are one entity is read as it is today.
          </p>
          <p v-if="text('description')" class="mt-2 line-clamp-4 text-surface-foreground">{{ text('description') }}</p>
          <dl
            v-if="facts.length"
            class="mt-2 grid grid-cols-[max-content_minmax(0,1fr)] gap-x-3 gap-y-0.5 text-xs"
            data-testid="attack-properties"
          >
            <template v-for="f in facts" :key="f.name">
              <dt class="text-muted">{{ f.label }}</dt>
              <dd class="break-words text-surface-foreground">
                {{ f.text }}
                <template v-for="(l, i) in f.links" :key="l.href">
                  <template v-if="i">, </template>
                  <a :href="l.href" target="_blank" rel="noopener noreferrer" class="text-primary underline">{{
                    l.text
                  }}</a>
                </template>
              </dd>
            </template>
          </dl>
          <p class="mt-1 flex flex-wrap gap-x-3 text-xs">
            <a
              v-if="web(text('url'))"
              :href="web(text('url'))"
              target="_blank"
              rel="noopener noreferrer"
              class="text-primary underline"
              >{{ text('number') || 'Source' }}</a
            >
            <button
              v-if="!attack.as_of"
              type="button"
              class="text-primary underline"
              :disabled="busy"
              data-testid="attack-connections"
              @click="connections()"
            >
              See it as a graph
            </button>
            <span v-else class="text-muted" data-testid="attack-no-graph">
              The graph shows the catalogues as they are now: clear the day to see this one in it.
            </span>
          </p>
        </header>

        <section v-if="concerned" aria-labelledby="risk-mine" data-testid="attack-assets">
          <h3 id="risk-mine" class="font-semibold text-surface-foreground">Your assets</h3>
          <p v-if="!concerned.assets" class="text-muted" data-testid="attack-assets-empty">
            You have recorded no assets, so nothing can be said of them.
            <button type="button" class="text-primary underline" @click="emit('go-view', 'assets')">Record them</button>
          </p>
          <template v-else>
            <ul
              v-if="concerned.findings.length"
              class="mt-1 divide-y divide-border rounded border border-border bg-surface"
            >
              <li v-for="f in concerned.findings" :key="f.id" class="px-3 py-2" :data-testid="`attack-asset-${f.asset.id}`">
                <p>
                  <strong class="text-surface-foreground">{{ `${f.asset.name} ${f.asset.version}`.trim() }}</strong>
                  <span class="text-muted"> · </span>{{ LEVEL[f.level]
                  }}<template v-if="f.subject.id !== attack.id"> ({{ f.subject.number || f.subject.label }})</template>
                </p>
                <p v-if="concerned.via.get(f.subject.id)" class="text-xs text-muted" data-testid="attack-asset-via">
                  {{ attack.label }} {{ concerned.via.get(f.subject.id)?.relationship }}
                  {{ f.subject.number || f.subject.label }} ({{ said(concerned.via.get(f.subject.id)?.sources ?? []) }}).
                  That it affects whoever has it is not stated.
                </p>
                <p v-if="f.country_named !== null" class="text-xs text-muted" data-testid="attack-asset-reach">
                  {{ reach(f, 'the place') }} No source says how far it reached.
                </p>
                <p v-if="f.fixed_in.length" class="text-xs">
                  <span class="font-medium text-surface-foreground">{{
                    f.level === 'affected_by_version' ? 'First version not affected:' : 'The stated ranges end before:'
                  }}</span>
                  {{ f.fixed_in.join(', ') }}
                </p>
                <p v-if="f.only_with.length" class="text-xs text-muted">
                  The source states this only together with: {{ f.only_with.join(', ') }}
                </p>
                <p v-if="f.only_for.length" class="text-xs text-muted">
                  The source states this only for: {{ f.only_for.join(', ') }}
                </p>
                <p v-if="f.conditions_vary" class="text-xs text-muted" data-testid="attack-asset-conditions-vary">
                  The source states this under conditions that differ from range to range: My assets shows them.
                </p>
                <p class="text-xs text-muted">
                  {{ watchedAs(f) }}<template v-if="f.status"> · your answer: {{ ANSWER[f.status.status] }}</template>
                </p>
              </li>
            </ul>
            <p v-if="concerned.outside.length" class="mt-1" data-testid="attack-assets-outside">
              <span class="font-medium text-surface-foreground">Not reached, by version:</span>
              {{ concerned.outside.map((o) => `${o.asset.name} ${o.asset.version}`.trim()).join(', ') }}
            </p>
            <p
              v-if="!concerned.findings.length && !concerned.outside.length"
              class="text-muted"
              data-testid="attack-assets-none"
            >
              None of the assets you recorded is matched to what this event bears on.
            </p>
            <p class="mt-1 text-xs text-muted" data-testid="attack-assets-watched">
              <template v-if="concerned.notWatched">
                {{ concerned.notWatched }} of your {{ concerned.assets }} assets are not watched: this says nothing
                of them.
              </template>
              <button
                type="button"
                class="text-primary underline"
                data-testid="attack-go-assets"
                @click="emit('go-view', 'assets')"
              >
                Open My assets
              </button>
            </p>
          </template>
        </section>

        <section v-if="attack.struck.length" aria-labelledby="risk-on" data-testid="attack-struck">
          <h3 id="risk-on" class="font-semibold text-surface-foreground">
            {{ attack.core === 'condition' ? 'What has it' : 'What it affects' }}
          </h3>
          <ul class="mt-1 divide-y divide-border rounded border border-border bg-surface">
            <li v-for="s in attack.struck" :key="s.id" class="px-3 py-2">
              <p>
                <span class="text-muted">{{ attack.label }} {{ s.relationship }}</span>{{ ' ' }}<strong
                  class="text-surface-foreground"
                  >{{ s.label }}</strong
                >
              </p>
              <p class="text-xs text-muted">According to {{ said(s.sources) }}.</p>
              <p v-for="p in s.provided_by" :key="p.id" class="text-xs text-muted" data-testid="attack-provider">
                Provided by <span class="text-surface-foreground">{{ p.label }}</span
                >, according to {{ said(p.sources) }}.
              </p>
            </li>
          </ul>
        </section>

        <section aria-labelledby="risk-who">
          <h3 id="risk-who" class="font-semibold text-surface-foreground">Who is at risk</h3>
          <p v-if="!groups.length" class="text-muted" data-testid="attack-nobody">
            No source we hold states who depends on this. That does not mean that nobody does.
          </p>
          <div v-for="g in groups" :key="g.id" class="mt-3" :data-testid="`risk-${g.id}`">
            <h4 class="text-xs font-semibold text-surface-foreground">{{ g.title }} ({{ g.rows.length }})</h4>
            <p class="text-xs text-muted">{{ g.hint }}</p>
            <ul class="mt-1 divide-y divide-border rounded border border-border bg-surface">
              <li v-for="r in g.rows" :key="`${r.who_id ?? r.who}|${r.named}`" class="px-3 py-2">
                <p>
                  <strong class="text-surface-foreground">{{ r.who }}</strong>
                  <span class="text-muted"> depends on </span>{{ r.named }}
                </p>
                <blockquote v-if="r.words[0]" class="mt-1 border-l-2 border-border pl-3 text-surface-foreground">
                  “{{ r.words[0].quote }}”
                  <footer class="text-xs text-muted">
                    <a
                      v-if="web(r.words[0].url)"
                      :href="web(r.words[0].url)"
                      target="_blank"
                      rel="noopener noreferrer"
                      class="text-primary underline"
                      >{{ r.words[0].document }}</a
                    >
                    <template v-else>{{ r.words[0].document }}</template>
                    <template v-if="r.words[0].date"> · {{ r.words[0].date }}</template>
                    <template v-if="age(r.words[0].date)"> · {{ age(r.words[0].date) }}</template>
                  </footer>
                </blockquote>
                <p v-if="r.impact" class="mt-1" data-testid="risk-impact">
                  <span class="font-medium text-surface-foreground">What they say it would do:</span>
                  “{{ r.impact }}”
                </p>
                <ol class="mt-1 text-xs text-muted" data-testid="risk-path">
                  <li v-for="(p, i) in r.path" :key="i">
                    {{ i + 1 }}. {{ p.from }} {{ p.relationship }} {{ p.to }}
                    <span>({{ said(p.sources) }})</span>
                  </li>
                </ol>
              </li>
            </ul>
          </div>
          <p v-if="groups.length" class="mt-2 text-xs text-muted">
            This shows who depends on it. It does not say that anyone here was hit.
          </p>
        </section>

        <section v-if="attack.behind.length" aria-labelledby="risk-by" data-testid="attack-behind">
          <h3 id="risk-by" class="font-semibold text-surface-foreground">Who is said to be behind it</h3>
          <ul class="ml-4 list-disc">
            <li v-for="b in attack.behind" :key="b.id">
              {{ b.label }} <span class="text-xs text-muted">(according to {{ said(b.sources) }})</span>
            </li>
          </ul>
        </section>

        <section
          v-for="group in alsoStated"
          :key="group.type + group.way"
          :aria-label="group.label"
          data-testid="attack-also-stated"
        >
          <h3 class="font-semibold text-surface-foreground">
            {{ group.label.charAt(0).toUpperCase() + group.label.slice(1) }}
          </h3>
          <ul class="ml-4 list-disc">
            <li v-for="e in group.entities" :key="e.id">
              {{ e.label }} <span class="text-xs text-muted">(according to {{ said(e.sources) }})</span>
              <dl v-if="e.facts.length" class="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-3 text-xs">
                <template v-for="f in e.facts" :key="f.name">
                  <dt class="text-muted">{{ f.label }}</dt>
                  <dd class="break-words text-surface-foreground">
                    {{ f.text }}
                    <template v-for="(l, i) in f.links" :key="l.href">
                      <template v-if="i">, </template>
                      <a :href="l.href" target="_blank" rel="noopener noreferrer" class="text-primary underline">{{
                        l.text
                      }}</a>
                    </template>
                  </dd>
                </template>
              </dl>
            </li>
          </ul>
          <p v-if="group.count > group.entities.length" class="text-xs text-muted">
            And {{ group.count - group.entities.length }} more.
          </p>
        </section>

        <section v-if="text('action') || attack.measures.length" aria-labelledby="risk-do">
          <h3 id="risk-do" class="font-semibold text-surface-foreground">What to do</h3>
          <p v-if="text('action')">{{ text('action') }}</p>
          <ul v-if="attack.measures.length" class="ml-4 list-disc">
            <li v-for="m in attack.measures" :key="m.label">
              {{ m.label }}
              <span class="text-xs text-muted"
                >(counters {{ m.against }} of its {{ attack.ways }} methods, according to {{ said(m.sources) }})</span
              >
            </li>
          </ul>
        </section>

        <section v-if="steps.length" aria-labelledby="risk-steps" data-testid="attack-steps">
          <h3 id="risk-steps" class="font-semibold text-surface-foreground">Step by step</h3>
          <ol class="ml-5 list-decimal">
            <li v-for="(s, i) in steps" :key="i">{{ s }}</li>
          </ol>
        </section>

        <section v-if="attack.used.length" aria-labelledby="risk-how">
          <h3 id="risk-how" class="font-semibold text-surface-foreground">How it was done</h3>
          <p v-for="group in attack.used" :key="group.label">
            <span class="text-muted">{{ group.label }}:</span> {{ brief(group.names) }}
          </p>
        </section>
        <section v-if="attack.documented.count" aria-labelledby="risk-docs" data-testid="attack-documented">
          <h3 id="risk-docs" class="font-semibold text-surface-foreground">
            Where it is documented ({{ attack.documented.count }})
          </h3>
          <ul class="ml-4 list-disc">
            <li v-for="d in attack.documented.documents" :key="d.id">
              <a
                v-if="web(d.url)"
                :href="web(d.url)"
                target="_blank"
                rel="noopener noreferrer"
                class="text-primary underline"
                >{{ d.label }}</a
              >
              <template v-else>{{ d.label }}</template>
              <span class="text-xs text-muted">
                <template v-if="d.published"> · {{ d.published }}</template> · {{ said(d.sources) }}</span
              >
            </li>
          </ul>
        </section>

        <section v-if="attack.mentioned.count" aria-labelledby="risk-named" data-testid="attack-mentioned">
          <h3 id="risk-named" class="font-semibold text-surface-foreground">
            Named in what we hold ({{ attack.mentioned.count }}{{ attack.mentioned.more ? ' or more' : '' }})
          </h3>
          <ul class="ml-4 list-disc">
            <li v-for="m in attack.mentioned.items" :key="m.slug">
              {{ m.title }}
              <span class="text-xs text-muted">
                <template v-if="m.published"> · {{ m.published }}</template> · names {{ m.names.join(', ') }}</span
              >
            </li>
          </ul>
          <p class="text-xs text-muted">By the name alone. Nothing joins a text’s entity to a catalogue’s.</p>
        </section>

        <footer class="text-xs text-muted" data-testid="attack-sources">
          <p>According to {{ said(attack.sources) }}.</p>
          <p v-if="attack.same.length">
            One entity in several catalogues: also {{ attack.same.map((s) => `${s.label} in ${s.datasets.join(', ')}`).join('; ') }}.
          </p>
        </footer>
      </article>
      <p v-else-if="!opening && !error" class="text-sm text-muted">Choose an event.</p>
    </div>
  </div>
</template>
