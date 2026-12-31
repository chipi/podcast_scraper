<script setup lang="ts">
/** A row over the graph: find a thing a dataset states, open it, go back to the corpus. */
import { computed, onMounted, ref, watch } from 'vue'
import { findKnowledge, type KnowledgeFound } from '../api/knowledgeApi'
import { useArtifactsStore } from '../stores/artifacts'
import { useGraphNavigationStore } from '../stores/graphNavigation'
import { useKnowledgeStore } from '../stores/knowledge'
import { useSubjectStore } from '../stores/subject'
import { StaleGeneration } from '../utils/staleGeneration'
import { DERIVED, HINTS, iconOf, LOOKS } from './kinds'

const store = useKnowledgeStore()
const artifacts = useArtifactsStore()
const subject = useSubjectStore()
const nav = useGraphNavigationStore()
const q = ref('')
/** Only entities of this type are looked for; empty for any. */
const only = ref('')
const found = ref<KnowledgeFound[]>([])
const searched = ref('')
const failed = ref('')
const active = ref(0)
const gate = new StaleGeneration()
let timer: ReturnType<typeof setTimeout> | undefined

onMounted(() => void store.hydrate())

/** The entity types there are entities of, by their name on screen. */
const types = computed(() =>
  Object.values(store.kinds)
    .map((k) => ({ name: k.name, label: k.label }))
    .sort((a, b) => a.label.localeCompare(b.label)),
)

/** Whether a line drawn now is a hint and not a stated relationship: the key says what it means. */
const hinted = computed(() => [...store.edges.values()].some((e) => HINTS.has(e.type)))
const derived = computed(() => [...store.edges.values()].some((e) => DERIVED.has(e.type)))

watch([q, only], ([value]) => {
  clearTimeout(timer)
  const text = value.trim()
  const seq = gate.bump()
  failed.value = ''
  if (text.length < 2) {
    found.value = []
    searched.value = ''
    return
  }
  timer = setTimeout(() => void search(text, seq), 200)
})

async function search(text: string, seq: number): Promise<void> {
  try {
    const got = await findKnowledge(text, 12, only.value)
    if (gate.isStale(seq)) return
    found.value = got.entities ?? []
    searched.value = text
    active.value = 0
  } catch (e) {
    if (!gate.isStale(seq)) failed.value = e instanceof Error ? e.message : String(e)
  }
}

const focus = computed(() => (store.focusId ? store.nodes.get(store.focusId) : undefined))

async function pick(thing: KnowledgeFound | undefined): Promise<void> {
  if (!thing) return
  gate.bump()
  q.value = ''
  found.value = []
  if (!(await store.open(thing.id))) return
  // Ask the canvas to focus it once drawn: the redraw drops the selection of a graph it replaces.
  nav.requestFocusNode(thing.id)
  subject.focusGraphNode(thing.id)
}

function clear(): void {
  store.close()
  subject.clearSubject()
}

function move(step: number): void {
  const n = found.value.length
  if (n) active.value = (active.value + step + n) % n
}
</script>

<template>
  <div
    v-if="store.available"
    class="relative z-20 flex shrink-0 flex-wrap items-center gap-2 border-b border-border px-2 py-1.5 text-xs"
    data-testid="knowledge-panel"
  >
    <select
      v-if="types.length"
      v-model="only"
      class="h-7 max-w-[11rem] rounded border border-border bg-surface px-1 text-surface-foreground"
      aria-label="Entity type to find"
      data-testid="knowledge-type"
    >
      <option value="">Any type</option>
      <option v-for="t in types" :key="t.name" :value="t.name">{{ t.label }}</option>
    </select>
    <div class="relative w-full max-w-sm">
      <input
        v-model="q"
        type="search"
        role="combobox"
        class="h-7 w-full rounded border border-border bg-surface px-2 text-surface-foreground placeholder:text-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
        placeholder="Find in reference data: a name, T1190, CVE-2023-34362"
        aria-label="Find in reference data"
        aria-controls="knowledge-results"
        :aria-expanded="found.length > 0"
        :aria-activedescendant="found.length ? `knowledge-result-${active}` : undefined"
        data-testid="knowledge-search"
        @keydown.down.prevent="move(1)"
        @keydown.up.prevent="move(-1)"
        @keydown.enter.prevent="pick(found[active])"
        @keydown.esc="q = ''"
      />
      <ul
        v-if="found.length"
        id="knowledge-results"
        role="listbox"
        aria-label="Entities found"
        class="absolute left-0 right-0 top-full mt-1 max-h-80 overflow-auto rounded border border-border bg-elevated shadow-lg"
        data-testid="knowledge-results"
      >
        <li
          v-for="(t, i) in found"
          :id="`knowledge-result-${i}`"
          :key="t.id"
          role="option"
          :aria-selected="i === active"
          class="flex cursor-pointer items-center gap-2 px-2 py-1.5"
          :class="i === active ? 'bg-overlay' : ''"
          @mousemove="active = i"
          @click="pick(t)"
        >
          <img
            v-if="iconOf(t.id, t.entity_type)"
            :src="iconOf(t.id, t.entity_type) ?? undefined"
            alt=""
            class="size-6 shrink-0"
          />
          <span
            v-else
            class="flex size-6 shrink-0 items-center justify-center rounded text-[10px] font-bold text-white"
            :style="{ backgroundColor: LOOKS[t.entity_type]?.background ?? '#495057' }"
            aria-hidden="true"
            >{{ store.kindLabel(t.entity_type).slice(0, 1) }}</span
          >
          <span class="min-w-0 flex-1">
            <span class="block truncate text-surface-foreground">{{ t.label }}</span>
            <span class="block truncate text-[10px] text-muted">
              {{
                [
                  store.kindLabel(t.entity_type),
                  t.number,
                  t.datasets.join(', '),
                  t.retired ? 'retired' : '',
                ]
                  .filter(Boolean)
                  .join(' · ')
              }}
            </span>
          </span>
        </li>
      </ul>
      <p
        v-else-if="searched && searched === q.trim()"
        class="absolute left-0 right-0 top-full mt-1 rounded border border-border bg-elevated px-2 py-1.5 text-muted shadow-lg"
        role="status"
      >
        Nothing in the reference data is called “{{ searched }}”{{ only ? ', of this type' : '' }}.
      </p>
    </div>
    <template v-if="store.isOpen">
      <span class="min-w-0 truncate text-muted" role="status" data-testid="knowledge-summary">
        <strong class="font-semibold text-surface-foreground">{{ focus?.label }}</strong>
        · {{ store.nodes.size }} entities, {{ store.edges.size }} relationships · double-click one to open its
        relationships
      </span>
      <span class="text-muted" data-testid="knowledge-key">
        Solid line: a catalogue states it.<template v-if="hinted">
          Dashed line: possibly the same entity, by name or number; nobody states it.</template
        ><template v-if="derived">
          Dotted line: derived by a rule from what catalogues state; the event’s page shows the path.</template
        >
      </span>
      <label
        v-if="artifacts.parsedList.length"
        class="ml-auto inline-flex items-center gap-1 text-muted"
      >
        <input v-model="store.withCorpus" type="checkbox" data-testid="knowledge-with-corpus" />
        with the corpus graph
      </label>
      <button
        type="button"
        class="rounded border border-border px-2 py-0.5 hover:bg-overlay"
        :class="artifacts.parsedList.length ? '' : 'ml-auto'"
        data-testid="knowledge-close"
        @click="clear"
      >
        Close reference data
      </button>
    </template>
    <span v-if="store.loading" class="text-muted" role="status">Loading…</span>
    <span v-if="failed || store.error" class="text-danger" role="alert">
      {{ failed || store.error }}
    </span>
  </div>
</template>
