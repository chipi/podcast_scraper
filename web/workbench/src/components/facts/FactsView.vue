<script setup lang="ts">
/** What authoritative sources state, one line each, with the evidence behind it when opened. */
import { onMounted, ref } from 'vue'

import { fetchStatedFacts, type StatedFact } from '../../api/knowledgeApi'
import { proofOf, useKnowledgeStore } from '../../stores/knowledge'
import { web } from '../../utils/webLink'

const emit = defineEmits<{ 'go-graph': [id: string] }>()

const PAGE = 50

const knowledge = useKnowledgeStore()
const q = ref('')
const reports = ref<StatedFact[]>([])
const reportsTotal = ref(0)
const loading = ref(false)
const error = ref<string | null>(null)
const opened = ref<string | null>(null)
const busy = ref<string | null>(null)
/** The latest request: an older answer that comes in after it is dropped. */
let asked = 0

async function load(more = false): Promise<void> {
  const mine = ++asked
  loading.value = true
  error.value = null
  if (!more) opened.value = null
  try {
    const r = await fetchStatedFacts(q.value.trim(), PAGE, more ? reports.value.length : 0)
    if (mine !== asked) return
    reports.value = [...(more ? reports.value : []), ...r.facts]
    reportsTotal.value = r.total
  } catch (e) {
    if (mine === asked) error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (mine === asked) loading.value = false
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

onMounted(async () => {
  void load()
  if (!knowledge.available) await knowledge.hydrate()
})
</script>

<template>
  <div class="mx-auto flex max-w-4xl flex-col gap-4" data-testid="facts-view">
    <div class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h2 class="text-base font-semibold text-surface-foreground">Stated facts</h2>
        <p class="text-xs text-muted">What catalogues and reports state, each with its source.</p>
      </div>
      <form class="flex flex-wrap items-end gap-2 text-xs" role="search" @submit.prevent="load()">
        <input
          v-model="q"
          type="search"
          class="w-48 rounded border border-border bg-surface px-2 py-1 text-surface-foreground"
          placeholder="Find by a name"
          aria-label="Find facts by a name in them"
          data-testid="facts-search"
        >
        <button type="submit" class="rounded border border-border px-2 py-1 hover:bg-overlay">Find</button>
      </form>
    </div>

    <p v-if="error" class="rounded border border-danger p-2 text-xs text-danger" role="alert" data-testid="facts-error">
      {{ error }}
    </p>

    <section v-if="reports.length" aria-labelledby="facts-reports" data-testid="facts-reports">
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
        @click="load(true)"
      >
        Show more
      </button>
    </section>

    <p v-if="loading" class="text-xs text-muted">Loading…</p>
    <p
      v-else-if="!error && !reports.length"
      class="text-sm text-muted"
      data-testid="facts-empty"
    >
      Nothing found.
    </p>
  </div>
</template>
