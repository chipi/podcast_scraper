<script setup lang="ts">
/**
 * The Library's source for an extension's catalogued type (#2850): its items, newest first, a page
 * at a time. A row opens the item in the rail, as an episode row does.
 */
import { onMounted, ref, watch } from 'vue'
import { fetchCorpusEpisodes, type CorpusEpisodeListItem } from '../../api/corpusLibraryApi'
import { useDocumentReaderStore } from '../../stores/documentReader'
import { useShellStore } from '../../stores/shell'
import { useSubjectStore } from '../../stores/subject'
import { contentTypeLabel } from '../../utils/contentTypes'
import { StaleGeneration } from '../../utils/staleGeneration'

const props = defineProps<{ contentType: string }>()

const shell = useShellStore()
const subject = useSubjectStore()
const reader = useDocumentReaderStore()
const items = ref<CorpusEpisodeListItem[]>([])
const cursor = ref<string | null>(null)
const total = ref<number | null>(null)
const loading = ref(false)
const error = ref<string | null>(null)
const gate = new StaleGeneration()

async function load(append: boolean): Promise<void> {
  const root = shell.corpusPath.trim()
  if (!root || !shell.healthStatus) return
  const seq = gate.bump()
  loading.value = true
  error.value = null
  try {
    const body = await fetchCorpusEpisodes(root, {
      contentType: props.contentType,
      limit: 50,
      cursor: append ? (cursor.value ?? undefined) : undefined,
    })
    if (gate.isStale(seq)) return
    items.value = append ? [...items.value, ...body.items] : body.items
    cursor.value = body.next_cursor ?? null
    total.value = body.total ?? null
  } catch (e) {
    if (gate.isStale(seq)) return
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (gate.isCurrent(seq)) loading.value = false
  }
}

function open(item: CorpusEpisodeListItem): void {
  reader.ask(item.metadata_relative_path)
  subject.focusEpisode(item.metadata_relative_path, { uiTitle: item.episode_title })
}

onMounted(() => void load(false))
watch(
  () => [shell.corpusPath, shell.healthStatus],
  () => void load(false),
)
</script>

<template>
  <div class="min-h-0 flex-1 overflow-y-auto" data-testid="library-type-list">
    <p v-if="error" class="text-sm text-danger">{{ error }}</p>
    <p v-else-if="!loading && items.length === 0" class="text-sm text-muted">
      No {{ contentTypeLabel(contentType) }} items.
    </p>
    <p v-if="total != null && items.length > 0" class="mb-2 text-[11px] text-muted">
      {{ items.length }} of {{ total }} · {{ contentTypeLabel(contentType) }}
    </p>
    <ul class="space-y-1">
      <li v-for="item in items" :key="item.metadata_relative_path">
        <button
          type="button"
          class="w-full rounded border border-border bg-surface px-3 py-2 text-left hover:bg-overlay focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
          data-testid="library-type-row"
          @click="open(item)"
        >
          <span class="block text-sm text-surface-foreground">{{ item.episode_title }}</span>
          <span class="block text-[11px] text-muted">
            {{ item.publish_date ?? 'No date' }}
            <template v-if="item.feed_display_title"> · {{ item.feed_display_title }}</template>
            <template v-if="!item.has_kg"> · no KG</template>
          </span>
        </button>
      </li>
    </ul>
    <button
      v-if="cursor"
      type="button"
      class="mt-2 text-xs font-medium text-primary hover:underline"
      :disabled="loading"
      data-testid="library-type-more"
      @click="load(true)"
    >
      Load more
    </button>
  </div>
</template>
