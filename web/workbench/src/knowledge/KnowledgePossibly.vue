<script setup lang="ts">
/**
 * For an entity found in a text: the catalogued entities it may be, by its exact name and a type
 * that fits. A suggestion for the reader: nothing joins the two.
 */
import { computed, onMounted, ref, watch } from 'vue'
import { fetchKnowledgePossibly, type KnowledgeFound } from '../api/knowledgeApi'
import type { NodeDetailContext } from '../extensions'
import { useKnowledgeStore } from '../stores/knowledge'

const props = defineProps<{ ctx: NodeDetailContext }>()
const store = useKnowledgeStore()

/** The types a text gives its entities that a catalogue may hold; a topic is no entity. */
const TEXT_TYPES = ['person', 'org', 'object']

const asked = computed(() => {
  const id = props.ctx.nodeId
  // `object:<scheme>:<key>` is a catalogue's own id: only a text's `object:<name>` is asked for.
  const fits = TEXT_TYPES.includes(id.split(':', 1)[0]) && id.split(':').length === 2
  return fits && !store.has(id) ? id : null
})

const found = ref<Omit<KnowledgeFound, 'number' | 'retired'>[]>([])

// The panel can open before anything else read which datasets are loaded: read it here too.
onMounted(() => {
  if (!store.available) void store.hydrate()
})

watch(
  [asked, () => store.available],
  async ([now, loaded]) => {
    found.value = []
    if (!now || !loaded) return
    try {
      const got = await fetchKnowledgePossibly(now)
      if (asked.value === now) found.value = got.entities ?? []
    } catch {
      // A server without reference data says nothing of it.
    }
  },
  { immediate: true },
)

async function open(id: string): Promise<void> {
  if (await store.open(id)) props.ctx.goGraph()
}
</script>

<template>
  <section v-if="found.length" class="space-y-1 text-xs" data-testid="knowledge-possibly">
    <h4 class="font-semibold text-surface-foreground">Possibly the same, in a catalogue</h4>
    <ul class="space-y-1">
      <li v-for="one in found" :key="one.id" class="text-muted">
        <button
          type="button"
          class="text-left text-primary underline"
          data-testid="knowledge-possibly-open"
          @click="open(one.id)"
        >
          {{ one.label }}
        </button>
        <span> ({{ store.kinds[one.entity_type]?.label ?? one.entity_type }})</span>
        <span class="block">{{ one.datasets.join(', ') }}</span>
      </li>
    </ul>
    <p class="text-muted">By its name alone. Nothing joins the two.</p>
  </section>
</template>
