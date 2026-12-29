<script setup lang="ts">
/**
 * A search hit of an extension's written type (#2850): its title, type, date and who it is
 * attributed to; the hit carries no text of the item. A type Studio lists opens the item at the
 * best-matching passage.
 */
import { computed } from 'vue'
import type { WrittenItem } from '../../api/searchApi'
import { useDocumentReaderStore } from '../../stores/documentReader'
import { useSubjectStore } from '../../stores/subject'
import { itemKindLabel } from '../../utils/contentTypes'

const props = defineProps<{ item: WrittenItem }>()

const subject = useSubjectStore()
const reader = useDocumentReaderStore()
const path = computed(() => props.item.metadata_relative_path?.trim() ?? '')

function open(): void {
  reader.ask(path.value, props.item.passage ?? null)
  subject.focusEpisode(path.value, { uiTitle: props.item.title })
}
</script>

<template>
  <div class="rounded border border-border bg-surface px-3 py-2" data-testid="search-written-row">
    <button
      v-if="path"
      type="button"
      class="text-left text-sm font-medium text-primary hover:underline"
      data-testid="search-written-open"
      @click="open()"
    >
      {{ item.title }}
    </button>
    <p v-else class="text-sm font-medium text-surface-foreground">{{ item.title }}</p>
    <p class="mt-0.5 text-[11px] text-muted" data-testid="search-written-meta">
      {{ itemKindLabel(item.content_type) }}
      <template v-if="item.published_at"> · {{ item.published_at.slice(0, 10) }}</template>
      <template v-if="item.attributed_to?.name"> · {{ item.attributed_to.name }}</template>
    </p>
  </div>
</template>
