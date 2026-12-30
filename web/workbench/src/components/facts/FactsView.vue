<script setup lang="ts">
import { onMounted, ref } from 'vue'

import { decideFact, fetchFacts, type Fact, type FactState, type FactWord } from '../../api/factsApi'

const PAGE = 50
const STATES: { id: FactState; label: string; hint: string }[] = [
  { id: 'new', label: 'To check', hint: 'Nobody has judged these yet.' },
  { id: 'right', label: 'Right', hint: 'A person said these are right.' },
  { id: 'wrong', label: 'Wrong', hint: 'A person said these are wrong. They are hidden everywhere else.' },
  { id: 'refused', label: 'Refused', hint: 'The checking model refused these. Mark one right to keep it.' },
  { id: 'shown', label: 'All shown', hint: 'Everything that is shown elsewhere.' },
]
/** One kind of fact covers using and needing: a speaker seldom says which. */
const VERB = {
  now: 'uses or needs',
  past: 'used or needed',
  ended: 'no longer uses or needs',
} as const

const state = ref<FactState>('new')
const q = ref('')
const facts = ref<Fact[]>([])
const total = ref(0)
const loading = ref(false)
const error = ref<string | null>(null)
const saving = ref<Set<number>>(new Set())
/** The latest request: an older answer that comes in after it is dropped. */
let asked = 0

async function load(more = false): Promise<void> {
  const mine = ++asked
  loading.value = true
  error.value = null
  // Facts judged on this screen have left the list behind it, so they do not count as read past.
  const offset = more ? facts.value.filter(inState).length : 0
  try {
    const got = await fetchFacts({ state: state.value, q: q.value, limit: PAGE, offset })
    if (mine !== asked) return
    const have = new Set(more ? facts.value.map((f) => f.id) : [])
    facts.value = [...(more ? facts.value : []), ...got.facts.filter((f) => !have.has(f.id))]
    total.value = got.total
  } catch (e) {
    if (mine === asked) error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (mine === asked) loading.value = false
  }
}

function inState(f: Fact): boolean {
  const word = f.decided
  if (state.value === 'new') return !word && f.checker === 'right'
  if (state.value === 'refused') return !word && f.checker === 'wrong'
  if (state.value === 'shown') return (word ?? f.checker) === 'right'
  return word === state.value
}

function pick(next: FactState): void {
  state.value = next
  facts.value = []
  total.value = 0
  void load()
}

async function decide(fact: Fact, word: FactWord | null): Promise<void> {
  if (saving.value.has(fact.id)) return
  saving.value = new Set(saving.value).add(fact.id)
  error.value = null
  try {
    const said = await decideFact(fact.id, word)
    const was = inState(fact)
    fact.decided = said.decided
    fact.reviewer = said.reviewer
    total.value += Number(inState(fact)) - Number(was)
  } catch (e) {
    error.value = `Not saved: ${e instanceof Error ? e.message : String(e)}`
  } finally {
    const left = new Set(saving.value)
    left.delete(fact.id)
    saving.value = left
  }
}

function moment(ms: number | null): string {
  if (ms === null) return ''
  const s = Math.floor(ms / 1000)
  const two = (n: number): string => String(n).padStart(2, '0')
  const h = Math.floor(s / 3600)
  const rest = `${two(Math.floor(s / 60) % 60)}:${two(s % 60)}`
  return h ? `${h}:${rest}` : rest
}

function where(f: Fact): string {
  const day = f.item.published_at?.slice(0, 10)
  return [f.source.title, f.item.title, day, moment(f.start_ms)].filter(Boolean).join(' · ')
}

onMounted(() => void load())
</script>

<template>
  <div class="mx-auto flex max-w-3xl flex-col gap-3" data-testid="facts-view">
    <div>
      <h2 class="text-base font-semibold text-surface-foreground">Facts</h2>
      <p class="text-xs text-muted">
        One thing uses or needs another, as a speaker said it. Read the bright words: do they say so?
      </p>
    </div>

    <div class="flex flex-wrap items-center gap-2 text-xs">
      <div class="flex gap-1 rounded border border-border bg-elevated p-0.5" role="group" aria-label="Which facts">
        <button
          v-for="s in STATES"
          :key="s.id"
          type="button"
          class="rounded px-3 py-1 font-medium"
          :class="
            state === s.id
              ? 'bg-primary text-primary-foreground'
              : 'text-elevated-foreground hover:bg-overlay'
          "
          :aria-pressed="state === s.id"
          :data-testid="`facts-state-${s.id}`"
          @click="pick(s.id)"
        >
          {{ s.label }}
        </button>
      </div>
      <form class="flex min-w-0 flex-1 gap-1" role="search" @submit.prevent="load()">
        <input
          v-model="q"
          type="search"
          class="min-w-0 flex-1 rounded border border-border bg-surface px-2 py-1 text-surface-foreground"
          placeholder="Find a name"
          aria-label="Find facts by a name in them"
          data-testid="facts-search"
        >
        <button type="submit" class="rounded border border-border px-2 py-1 hover:bg-overlay">Find</button>
      </form>
    </div>

    <p class="text-xs text-muted" data-testid="facts-count" aria-live="polite">
      {{ STATES.find((s) => s.id === state)?.hint }}
      <template v-if="!loading && !error">{{ total }} {{ total === 1 ? 'fact' : 'facts' }}.</template>
    </p>

    <p v-if="error" class="rounded border border-danger p-2 text-xs text-danger" role="alert" data-testid="facts-error">
      {{ error }}
    </p>

    <ul class="flex flex-col gap-2">
      <li
        v-for="f in facts"
        :key="f.id"
        class="rounded border border-border bg-surface p-3"
        :data-testid="`fact-${f.id}`"
      >
        <p class="text-sm text-surface-foreground">
          <strong>{{ f.from }}</strong>
          <span class="mx-1 text-muted">{{ VERB[f.held ?? 'now'] }}</span>
          <strong>{{ f.to }}</strong>
        </p>
        <blockquote class="mt-2 border-l-2 border-border pl-3 text-sm text-muted">
          <template v-if="f.before">… {{ f.before }}</template>
          <mark class="bg-transparent font-medium text-surface-foreground" :data-testid="`fact-quote-${f.id}`">{{ f.quote }}</mark>
          <template v-if="f.after">{{ f.after }} …</template>
          <footer v-if="f.speakers.length" class="text-xs text-muted">{{ f.speakers.join(', ') }}</footer>
        </blockquote>
        <p class="mt-2 text-xs text-muted">{{ where(f) }}</p>

        <div class="mt-3 flex flex-wrap items-center gap-2 text-sm">
          <template v-if="f.decided">
            <span :class="f.decided === 'right' ? 'text-success' : 'text-danger'" :data-testid="`fact-said-${f.id}`">
              {{ f.decided === 'right' ? 'Marked right' : 'Marked wrong' }}
            </span>
            <button
              type="button"
              class="rounded border border-border px-3 py-1 hover:bg-overlay"
              :disabled="saving.has(f.id)"
              :data-testid="`fact-undo-${f.id}`"
              @click="decide(f, null)"
            >
              Undo
            </button>
          </template>
          <template v-else>
            <button
              type="button"
              class="rounded border border-success px-4 py-1 font-medium text-success hover:bg-overlay"
              :disabled="saving.has(f.id)"
              :data-testid="`fact-right-${f.id}`"
              :aria-label="`Right: ${f.from} ${VERB[f.held ?? 'now']} ${f.to}`"
              @click="decide(f, 'right')"
            >
              Right
            </button>
            <button
              type="button"
              class="rounded border border-danger px-4 py-1 font-medium text-danger hover:bg-overlay"
              :disabled="saving.has(f.id)"
              :data-testid="`fact-wrong-${f.id}`"
              :aria-label="`Wrong: ${f.from} ${VERB[f.held ?? 'now']} ${f.to}`"
              @click="decide(f, 'wrong')"
            >
              Wrong
            </button>
          </template>
        </div>
      </li>
    </ul>

    <p v-if="loading" class="text-xs text-muted">Loading…</p>
    <p v-else-if="!facts.length && !error" class="text-sm text-muted" data-testid="facts-empty">
      Nothing here.
    </p>
    <button
      v-if="!loading && facts.filter(inState).length < total"
      type="button"
      class="self-center rounded border border-border px-4 py-1 text-sm hover:bg-overlay"
      data-testid="facts-more"
      @click="load(true)"
    >
      Show more
    </button>
  </div>
</template>
