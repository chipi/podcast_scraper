<script setup lang="ts">
/** What the reference sources know by the name that is searched for: a group, a product, a country, an
 * event. A click opens it on the graph with what it is linked to. */
import { onMounted, ref, watch } from 'vue'

import { findKnowledge, type KnowledgeFound } from '../../api/knowledgeApi'
import { iconOf } from '../../knowledge/kinds'
import { useKnowledgeStore } from '../../stores/knowledge'
import { useSearchStore } from '../../stores/search'
import { StaleGeneration } from '../../utils/staleGeneration'

const emit = defineEmits<{ 'open-known': [id: string] }>()

const MOST = 8
const search = useSearchStore()
const knowledge = useKnowledgeStore()
const found = ref<KnowledgeFound[]>([])
const failed = ref('')
const gate = new StaleGeneration()
let timer: ReturnType<typeof setTimeout> | undefined

onMounted(() => {
  if (!Object.keys(knowledge.kinds).length) void knowledge.hydrate()
})

watch(
  () => search.query,
  (value) => {
    clearTimeout(timer)
    const seq = gate.bump()
    failed.value = ''
    const text = value.trim()
    // A sentence is a question to the corpus, not a name.
    if (text.length < 3 || text.split(/\s+/).length > 8) {
      found.value = []
      return
    }
    timer = setTimeout(async () => {
      try {
        const got = await findKnowledge(text, MOST)
        // A server without reference data may answer with no list at all.
        if (!gate.isStale(seq)) found.value = got.entities ?? []
      } catch {
        // The corpus search beside it goes on: this is an extra, and a server without it is no fault.
        if (!gate.isStale(seq)) found.value = []
      }
    }, 250)
  },
  { immediate: true },
)

async function open(id: string): Promise<void> {
  failed.value = ''
  if (await knowledge.open(id)) emit('open-known', id)
  else failed.value = knowledge.error ?? 'It could not be opened.'
}
</script>

<template>
  <section
    v-if="found.length"
    class="mb-2 rounded border border-border bg-surface px-3 py-2 text-xs"
    aria-label="Entities with this name"
    data-testid="known-things"
  >
    <h3 class="mb-1 font-medium text-surface-foreground">
      {{ found[0]?.guess ? 'Nothing known by that name. Did you mean' : 'Entities' }}
    </h3>
    <ul class="flex flex-wrap gap-1.5">
      <li v-for="t in found" :key="t.id">
        <button
          type="button"
          class="max-w-xs truncate rounded border border-border bg-elevated px-2 py-1 text-left hover:bg-overlay"
          :title="`${t.label} (${knowledge.kindLabel(t.entity_type)}, ${t.datasets.join(', ')})`"
          :data-testid="`known-${t.id}`"
          @click="open(t.id)"
        >
          <img
            v-if="iconOf(t.id, t.entity_type)"
            :src="iconOf(t.id, t.entity_type) ?? undefined"
            alt=""
            class="mr-1 inline size-4 align-text-bottom"
          />
          <span class="text-muted">{{ knowledge.kindLabel(t.entity_type) }}</span>
          <span class="ml-1 text-surface-foreground">{{ t.label }}</span>
        </button>
      </li>
    </ul>
    <p v-if="failed" class="mt-1 text-danger" role="alert">{{ failed }}</p>
  </section>
</template>
