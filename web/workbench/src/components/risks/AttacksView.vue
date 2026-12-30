<script setup lang="ts">
/** Something happens, an attack or a shortage: who is at risk by it, in their own words, and what could it do to them. */
import { computed, onMounted, ref } from 'vue'

import {
  decideName,
  fetchAttack,
  fetchAttacks,
  type Attack,
  type AtRisk,
  type AttackRow,
  type NameWord,
} from '../../api/attacksApi'
import { useKnowledgeStore } from '../../stores/knowledge'
import { StaleGeneration } from '../../utils/staleGeneration'

const emit = defineEmits<{ 'go-graph': [id: string] }>()

const PAGE = 50
const knowledge = useKnowledgeStore()
const q = ref('')
const touching = ref(true)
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

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

async function load(more = false): Promise<void> {
  const seq = lists.bump()
  loading.value = true
  error.value = null
  try {
    const got = await fetchAttacks({
      q: q.value.trim(),
      touching: touching.value,
      limit: PAGE,
      offset: more ? rows.value.length : 0,
    })
    if (lists.isStale(seq)) return
    rows.value = more ? [...rows.value, ...got.attacks] : got.attacks
    total.value = got.total
    if (!more && !rows.value.some((r) => r.id === chosen.value)) {
      const first = rows.value[0]
      if (first) void open(first.id)
      else {
        details.bump()
        chosen.value = null
        attack.value = null
      }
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
    const got = await fetchAttack(id)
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

/** A name settled here is settled for every attack, so both the attack and the list are read again. */
async function settle(r: AtRisk, word: NameWord | null): Promise<void> {
  if (busy.value || !attack.value) return
  busy.value = true
  error.value = null
  try {
    await decideName(r.named, r.target, word)
    await Promise.all([open(attack.value.id), load()])
  } catch (e) {
    error.value = `Not saved: ${message(e)}`
  } finally {
    busy.value = false
  }
}

async function connections(): Promise<void> {
  if (busy.value || !attack.value) return
  busy.value = true
  const id = attack.value.id
  try {
    if (!knowledge.available) await knowledge.hydrate()
    if (await knowledge.follow(id)) emit('go-graph', id)
    else error.value = knowledge.error ?? 'The connections could not be read.'
  } finally {
    busy.value = false
  }
}

const GROUPS: { id: string; title: string; hint: string; has: (r: AtRisk) => boolean }[] = [
  {
    id: 'product',
    title: 'Name it themselves',
    hint: 'They wrote that they use or need exactly this.',
    has: (r) => r.sure && r.level === 'product',
  },
  {
    id: 'maker',
    title: 'Name its maker only',
    hint: 'They use something by the same maker. It may be another product.',
    has: (r) => r.sure && r.level === 'maker',
  },
  {
    id: 'kind',
    title: 'Name only this kind of thing',
    hint: 'They use such a thing, and do not say whose. It may be another maker’s.',
    has: (r) => r.sure && r.level === 'kind',
  },
  {
    id: 'unclear',
    title: 'Not clear: is it the same?',
    hint: 'The name is close. Your answer counts for every event.',
    has: (r) => !r.sure,
  },
]
const groups = computed(() =>
  GROUPS.map((g) => ({ ...g, rows: (attack.value?.at_risk ?? []).filter(g.has) })).filter(
    (g) => g.rows.length,
  ),
)

function text(key: string): string {
  const v = attack.value?.props[key]
  return typeof v === 'string' ? v : ''
}

const steps = computed(() => {
  const v = attack.value?.props.steps
  return Array.isArray(v) ? v.map(String).slice(0, 25) : []
})

/** Only an http(s) address is offered as a link: the text comes from a file. */
function web(url: string): string {
  return /^https?:\/\//i.test(url) ? url : ''
}

/** How long before or after the attack the words were written: old words may no longer hold. */
function age(written: string): string {
  const from = Date.parse(written)
  const known = attack.value?.known_on ?? ''
  const to = Date.parse(known.length === 7 ? `${known}-15` : known)
  if (Number.isNaN(from) || Number.isNaN(to)) return ''
  const months = Math.round(Math.abs(to - from) / 2_629_800_000)
  const side = to >= from ? 'before' : 'after'
  if (months < 1) return `written days ${side} it became known`
  const many = months < 24 ? months : Math.round(months / 12)
  const unit = months < 24 ? 'month' : 'year'
  return `written ${many} ${unit}${many === 1 ? '' : 's'} ${side} it became known`
}

function count(r: AttackRow): string {
  return [
    r.at_risk && `${r.at_risk} at risk`,
    r.maybe && `${r.maybe} maybe`,
    r.unclear && `${r.unclear} not clear`,
  ]
    .filter(Boolean)
    .join(', ')
}

function brief(list: string[], most = 8): string {
  const rest = list.length - most
  return list.slice(0, most).join(', ') + (rest > 0 ? ` and ${rest} more` : '')
}

onMounted(() => {
  void load()
  // The names of the kinds come with the declared types.
  if (!Object.keys(knowledge.kinds).length) void knowledge.hydrate()
})
</script>

<template>
  <div class="flex min-h-0 flex-1 gap-4" data-testid="attacks-view">
    <div class="flex w-80 shrink-0 flex-col gap-2 overflow-y-auto pr-1">
      <form class="flex gap-1 text-xs" role="search" @submit.prevent="load()">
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
        <input v-model="touching" type="checkbox" data-testid="attacks-touching" @change="load()">
        Only where someone may be at risk
      </label>
      <p class="text-xs text-muted" aria-live="polite" data-testid="attacks-count">
        {{ loading ? 'Loading…' : `${total} events, latest first` }}
      </p>
      <ul class="flex flex-col gap-1">
        <li v-for="r in rows" :key="r.id">
          <button
            type="button"
            class="w-full rounded border px-3 py-2 text-left hover:bg-overlay"
            :class="chosen === r.id ? 'border-primary bg-elevated' : 'border-border bg-surface'"
            :aria-current="chosen === r.id ? 'true' : undefined"
            :data-testid="`attack-${r.id}`"
            @click="open(r.id)"
          >
            <span class="block text-sm font-medium text-surface-foreground">{{ r.label }}</span>
            <span class="block text-xs text-muted">{{ [knowledge.kindLabel(r.kind), r.known_on, r.number].filter(Boolean).join(' · ') }}</span>
            <span class="block text-xs" :class="r.at_risk ? 'text-danger' : 'text-muted'">{{ count(r) }}</span>
          </button>
        </li>
      </ul>
      <button
        v-if="rows.length < total"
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
            {{ knowledge.kindLabel(attack.kind) }}<template v-if="attack.known_on"> · known since {{ attack.known_on }}</template>
            <template v-if="attack.by.length"> · done by {{ attack.by.join(', ') }}</template>
            <template v-if="attack.struck.length"> · hit {{ attack.struck.map((s) => s.label).join(', ') }}</template>
          </p>
          <p v-if="text('description')" class="mt-2 line-clamp-4 text-surface-foreground">{{ text('description') }}</p>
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
              type="button"
              class="text-primary underline"
              :disabled="busy"
              data-testid="attack-connections"
              @click="connections()"
            >
              See it as a graph
            </button>
          </p>
        </header>

        <section aria-labelledby="risk-who">
          <h3 id="risk-who" class="font-semibold text-surface-foreground">Who is at risk</h3>
          <p v-if="!groups.length" class="text-muted" data-testid="attack-nobody">
            Nobody whose words we have read names this. That does not mean that nobody uses it.
          </p>
          <div v-for="g in groups" :key="g.id" class="mt-3" :data-testid="`risk-${g.id}`">
            <h4 class="text-xs font-semibold text-surface-foreground">{{ g.title }} ({{ g.rows.length }})</h4>
            <p class="text-xs text-muted">{{ g.hint }}</p>
            <ul class="mt-1 divide-y divide-border rounded border border-border bg-surface">
              <li v-for="r in g.rows" :key="`${r.who}|${r.name_key}`" class="px-3 py-2">
                <p>
                  <strong class="text-surface-foreground">{{ r.who }}</strong>
                  <span class="text-muted"> names </span>{{ r.named }}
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
                <p v-if="g.id === 'unclear'" class="mt-2 flex flex-wrap items-center gap-2 text-xs">
                  <span>Is “{{ r.named }}” the same as {{ r.struck }}, or by its maker?</span>
                  <button
                    type="button"
                    class="rounded border border-border px-2 py-0.5 hover:bg-overlay"
                    :disabled="busy"
                    data-testid="name-same"
                    @click="settle(r, 'same')"
                  >
                    Yes
                  </button>
                  <button
                    type="button"
                    class="rounded border border-border px-2 py-0.5 hover:bg-overlay"
                    :disabled="busy"
                    data-testid="name-different"
                    @click="settle(r, 'different')"
                  >
                    No
                  </button>
                </p>
                <p v-else-if="r.decided" class="mt-1 text-xs text-muted">
                  Confirmed by a person.
                  <button
                    type="button"
                    class="underline"
                    :disabled="busy"
                    data-testid="name-undo"
                    @click="settle(r, null)"
                  >
                    Undo
                  </button>
                </p>
              </li>
            </ul>
          </div>
          <p v-if="groups.length" class="mt-2 text-xs text-muted">
            This shows who depends on it. It does not say that anyone here was hit.
          </p>
        </section>

        <section v-if="text('action') || attack.measures.length" aria-labelledby="risk-do">
          <h3 id="risk-do" class="font-semibold text-surface-foreground">What to do</h3>
          <p v-if="text('likely_to_be_attacked')" class="text-muted">
            Likely to be attacked within a month: {{ text('likely_to_be_attacked') }}.
          </p>
          <p v-if="text('action')">{{ text('action') }}</p>
          <ul v-if="attack.measures.length" class="ml-4 list-disc">
            <li v-for="m in attack.measures" :key="m.label">
              {{ m.label }} <span class="text-xs text-muted">(helps against {{ m.against }} of its methods)</span>
            </li>
          </ul>
        </section>

        <section v-if="steps.length" aria-labelledby="risk-steps" data-testid="attack-steps">
          <h3 id="risk-steps" class="font-semibold text-surface-foreground">Step by step</h3>
          <ol class="ml-5 list-decimal">
            <li v-for="(s, i) in steps" :key="i">{{ s }}</li>
          </ol>
        </section>

        <section v-if="attack.tools.length || attack.ways.length" aria-labelledby="risk-how">
          <h3 id="risk-how" class="font-semibold text-surface-foreground">How it was done</h3>
          <p v-if="attack.tools.length"><span class="text-muted">With:</span> {{ brief(attack.tools) }}</p>
          <p v-if="attack.ways.length"><span class="text-muted">Methods:</span> {{ brief(attack.ways) }}</p>
        </section>
      </article>
      <p v-else-if="!opening && !error" class="text-sm text-muted">Choose an event.</p>
    </div>
  </div>
</template>
