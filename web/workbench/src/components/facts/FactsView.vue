<script setup lang="ts">
/** A catalogue of facts: one line each, with the words behind it and an admin's say when opened. */
import { computed, onMounted, ref } from 'vue'

import { decideFact, fetchFacts, type Fact, type FactState, type FactWord } from '../../api/factsApi'
import { fetchStatedFacts, type StatedFact } from '../../api/knowledgeApi'
import { proofOf, useKnowledgeStore } from '../../stores/knowledge'

const emit = defineEmits<{ 'go-graph': [id: string] }>()

const PAGE = 50
type From = 'all' | 'talk' | 'reports'
const CHECKED: { id: FactState; label: string }[] = [
  { id: 'shown', label: 'All' },
  { id: 'new', label: 'Not checked by a person' },
  { id: 'right', label: 'Marked right' },
  { id: 'wrong', label: 'Marked wrong' },
  { id: 'refused', label: 'Refused by the model' },
]
/** One kind of fact covers using and needing: a speaker seldom says which. */
const VERB = {
  now: 'uses or needs',
  past: 'used or needed',
  ended: 'no longer uses or needs',
} as const

const knowledge = useKnowledgeStore()
const from = ref<From>('all')
const checked = ref<FactState>('shown')
const q = ref('')
const talk = ref<Fact[]>([])
const talkTotal = ref(0)
const reports = ref<StatedFact[]>([])
const reportsTotal = ref(0)
const loading = ref(false)
const error = ref<string | null>(null)
const opened = ref<string | null>(null)
const busy = ref<string | null>(null)
/** The latest request: an older answer that comes in after it is dropped. */
let asked = 0

/** A person's word is kept for facts from talk only, so asking for one leaves the reports out. */
const showReports = computed(() => from.value !== 'talk' && checked.value === 'shown')
const showTalk = computed(() => from.value !== 'reports')

async function load(more?: 'talk' | 'reports'): Promise<void> {
  const mine = ++asked
  loading.value = true
  error.value = null
  if (!more) opened.value = null
  const readTalk = showTalk.value && more !== 'reports'
  const readReports = showReports.value && more !== 'talk'
  // Facts judged on this screen have left the list behind it, so they do not count as read past.
  const talkFrom = more ? talk.value.filter(inState).length : 0
  try {
    const [t, r] = await Promise.all([
      readTalk
        ? fetchFacts({ state: checked.value, q: q.value, limit: PAGE, offset: talkFrom })
        : null,
      readReports ? fetchStatedFacts(q.value.trim(), PAGE, more ? reports.value.length : 0) : null,
    ])
    if (mine !== asked) return
    if (t) {
      const have = new Set(more ? talk.value.map((f) => f.id) : [])
      talk.value = [...(more ? talk.value : []), ...t.facts.filter((f) => !have.has(f.id))]
      talkTotal.value = t.total
    }
    if (r) {
      reports.value = [...(more ? reports.value : []), ...r.facts]
      reportsTotal.value = r.total
    }
  } catch (e) {
    if (mine === asked) error.value = message(e)
  } finally {
    if (mine === asked) loading.value = false
  }
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

function inState(f: Fact): boolean {
  const word = f.decided
  if (checked.value === 'new') return !word && f.checker === 'right'
  if (checked.value === 'refused') return !word && f.checker === 'wrong'
  if (checked.value === 'shown') return (word ?? f.checker) === 'right'
  return word === checked.value
}

async function decide(fact: Fact, word: FactWord | null): Promise<void> {
  if (busy.value) return
  busy.value = `talk-${fact.id}`
  error.value = null
  try {
    const said = await decideFact(fact.id, word)
    const was = inState(fact)
    fact.decided = said.decided
    fact.reviewer = said.reviewer
    talkTotal.value += Number(inState(fact)) - Number(was)
  } catch (e) {
    error.value = `Not saved: ${message(e)}`
  } finally {
    busy.value = null
  }
}

async function connections(fact: StatedFact): Promise<void> {
  if (busy.value) return
  busy.value = `reports-${fact.key}`
  error.value = null
  try {
    if (!knowledge.available) await knowledge.hydrate()
    if (await knowledge.follow(fact.from.id)) emit('go-graph', fact.from.id)
    else error.value = knowledge.error ?? 'The connections could not be read.'
  } finally {
    busy.value = null
  }
}

function toggle(id: string): void {
  opened.value = opened.value === id ? null : id
}

function moment(ms: number | null): string {
  if (ms === null) return ''
  const s = Math.floor(ms / 1000)
  const two = (n: number): string => String(n).padStart(2, '0')
  const h = Math.floor(s / 3600)
  const rest = `${two(Math.floor(s / 60) % 60)}:${two(s % 60)}`
  return h ? `${h}:${rest}` : rest
}

function said(f: Fact): string {
  const day = f.item.published_at?.slice(0, 10)
  return [f.speakers.join(', '), f.item.title, day, moment(f.start_ms)].filter(Boolean).join(' · ')
}

/** Only an http(s) address is offered as a link: the text comes from a file. */
function web(url: string): string {
  return /^https?:\/\//i.test(url) ? url : ''
}

onMounted(async () => {
  void load()
  if (!knowledge.available) await knowledge.hydrate()
})
</script>

<template>
  <div class="mx-auto flex max-w-4xl flex-col gap-4" data-testid="facts-view">
    <div class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h2 class="text-base font-semibold text-surface-foreground">Facts</h2>
        <p class="text-xs text-muted">What uses or needs what, with the words that say so.</p>
      </div>
      <form class="flex flex-wrap items-end gap-2 text-xs" role="search" @submit.prevent="load()">
        <label class="flex flex-col gap-0.5 text-muted">
          From
          <select
            v-model="from"
            class="rounded border border-border bg-surface px-2 py-1 text-surface-foreground"
            data-testid="facts-from"
            @change="load()"
          >
            <option value="all">Everywhere</option>
            <option value="reports">Reports and catalogues</option>
            <option value="talk">Podcasts</option>
          </select>
        </label>
        <label class="flex flex-col gap-0.5 text-muted">
          Checked
          <select
            v-model="checked"
            class="rounded border border-border bg-surface px-2 py-1 text-surface-foreground"
            data-testid="facts-checked"
            @change="load()"
          >
            <option v-for="c in CHECKED" :key="c.id" :value="c.id">{{ c.label }}</option>
          </select>
        </label>
        <input
          v-model="q"
          type="search"
          class="w-48 rounded border border-border bg-surface px-2 py-1 text-surface-foreground"
          placeholder="Find a company or thing"
          aria-label="Find facts by a name in them"
          data-testid="facts-search"
        >
        <button type="submit" class="rounded border border-border px-2 py-1 hover:bg-overlay">Find</button>
      </form>
    </div>

    <p v-if="error" class="rounded border border-danger p-2 text-xs text-danger" role="alert" data-testid="facts-error">
      {{ error }}
    </p>

    <section v-if="showReports && reports.length" aria-labelledby="facts-reports" data-testid="facts-reports">
      <h3 id="facts-reports" class="mb-1 text-xs font-semibold text-muted">
        From reports and catalogues ({{ reportsTotal }})
      </h3>
      <ul class="divide-y divide-border rounded border border-border bg-surface">
        <li v-for="f in reports" :key="f.key" :data-testid="`stated-${f.key}`">
          <button
            type="button"
            class="flex w-full flex-wrap items-baseline gap-x-2 px-3 py-2 text-left text-sm hover:bg-overlay"
            :aria-expanded="opened === `reports-${f.key}`"
            @click="toggle(`reports-${f.key}`)"
          >
            <strong class="text-surface-foreground">{{ f.from.label }}</strong>
            <span class="text-muted">{{ knowledge.linkLabel(f.type) }}</span>
            <strong class="text-surface-foreground">{{ f.to.label }}</strong>
            <span class="ml-auto text-xs text-muted">{{ proofOf({ proof: f.proof })[0]?.date }}</span>
          </button>
          <div v-if="opened === `reports-${f.key}`" class="flex flex-col gap-2 px-3 pb-3 text-sm">
            <blockquote
              v-for="(p, i) in proofOf({ proof: f.proof })"
              :key="i"
              class="border-l-2 border-border pl-3 text-surface-foreground"
            >
              “{{ p.quote }}”
              <footer class="text-xs text-muted">
                <a
                  v-if="web(p.url)"
                  :href="web(p.url)"
                  target="_blank"
                  rel="noopener noreferrer"
                  class="text-primary underline"
                  >{{ p.document }}</a
                >
                <template v-else>{{ p.document }}</template>
                <template v-if="p.date"> · {{ p.date }}</template>
              </footer>
            </blockquote>
            <p v-if="f.checked" class="text-xs text-muted">{{ f.checked }}</p>
            <button
              type="button"
              class="self-start rounded border border-border px-3 py-1 text-xs hover:bg-overlay"
              :disabled="busy !== null"
              :data-testid="`stated-connections-${f.key}`"
              @click="connections(f)"
            >
              See connections
            </button>
          </div>
        </li>
      </ul>
      <button
        v-if="reports.length < reportsTotal"
        type="button"
        class="mt-2 rounded border border-border px-3 py-1 text-xs hover:bg-overlay"
        :disabled="loading"
        data-testid="facts-more-reports"
        @click="load('reports')"
      >
        Show more
      </button>
    </section>

    <section v-if="showTalk && talk.length" aria-labelledby="facts-talk" data-testid="facts-talk">
      <h3 id="facts-talk" class="mb-1 text-xs font-semibold text-muted">From podcasts ({{ talkTotal }})</h3>
      <ul class="divide-y divide-border rounded border border-border bg-surface">
        <li v-for="f in talk" :key="f.id" :data-testid="`fact-${f.id}`">
          <button
            type="button"
            class="flex w-full flex-wrap items-baseline gap-x-2 px-3 py-2 text-left text-sm hover:bg-overlay"
            :aria-expanded="opened === `talk-${f.id}`"
            :data-testid="`fact-open-${f.id}`"
            @click="toggle(`talk-${f.id}`)"
          >
            <strong class="text-surface-foreground">{{ f.from }}</strong>
            <span class="text-muted">{{ VERB[f.held ?? 'now'] }}</span>
            <strong class="text-surface-foreground">{{ f.to }}</strong>
            <span class="ml-auto text-xs text-muted">{{ f.source.title }}</span>
          </button>
          <div v-if="opened === `talk-${f.id}`" class="flex flex-col gap-2 px-3 pb-3 text-sm">
            <blockquote class="border-l-2 border-border pl-3 text-muted">
              <template v-if="f.before">… {{ f.before }}</template>
              <mark class="bg-transparent font-medium text-surface-foreground" :data-testid="`fact-quote-${f.id}`">{{ f.quote }}</mark>
              <template v-if="f.after">{{ f.after }} …</template>
              <footer class="mt-1 text-xs">{{ said(f) }}</footer>
            </blockquote>
            <div class="flex flex-wrap items-center gap-2 text-xs text-muted">
              <template v-if="f.decided">
                <span :data-testid="`fact-said-${f.id}`">
                  {{ f.decided === 'right' ? 'Marked right' : 'Marked wrong' }}
                </span>
                <button
                  type="button"
                  class="rounded border border-border px-2 py-0.5 hover:bg-overlay"
                  :disabled="busy !== null"
                  :data-testid="`fact-undo-${f.id}`"
                  @click="decide(f, null)"
                >
                  Undo
                </button>
              </template>
              <template v-else>
                <span>Do the bright words say so?</span>
                <button
                  type="button"
                  class="rounded border border-border px-2 py-0.5 hover:bg-overlay"
                  :disabled="busy !== null"
                  :data-testid="`fact-right-${f.id}`"
                  @click="decide(f, 'right')"
                >
                  Right
                </button>
                <button
                  type="button"
                  class="rounded border border-border px-2 py-0.5 hover:bg-overlay"
                  :disabled="busy !== null"
                  :data-testid="`fact-wrong-${f.id}`"
                  @click="decide(f, 'wrong')"
                >
                  Wrong
                </button>
              </template>
            </div>
          </div>
        </li>
      </ul>
      <button
        v-if="talk.filter(inState).length < talkTotal"
        type="button"
        class="mt-2 rounded border border-border px-3 py-1 text-xs hover:bg-overlay"
        :disabled="loading"
        data-testid="facts-more"
        @click="load('talk')"
      >
        Show more
      </button>
    </section>

    <p v-if="loading" class="text-xs text-muted">Loading…</p>
    <p
      v-else-if="!error && !(showTalk && talk.length) && !(showReports && reports.length)"
      class="text-sm text-muted"
      data-testid="facts-empty"
    >
      Nothing found.
    </p>
  </div>
</template>
