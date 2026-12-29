<script setup lang="ts">
/**
 * A search hit of an extension's written type (#2850): its title, type, date and who it is
 * attributed to. Metadata only; the hit carries no text of the item.
 */
import type { WrittenItem } from '../../api/searchApi'
import { contentTypeLabel } from '../../utils/contentTypes'

defineProps<{ item: WrittenItem }>()
</script>

<template>
  <div class="rounded border border-border bg-surface px-3 py-2" data-testid="search-written-row">
    <p class="text-sm font-medium text-surface-foreground">{{ item.title }}</p>
    <p class="mt-0.5 text-[11px] text-muted">
      {{ contentTypeLabel(item.content_type) }}
      <template v-if="item.published_at"> · {{ item.published_at.slice(0, 10) }}</template>
      <template v-if="item.attributed_to?.name"> · {{ item.attributed_to.name }}</template>
    </p>
  </div>
</template>
