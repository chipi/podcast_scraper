<script setup lang="ts">
/**
 * Search filter chip bar. Merged Search + Explore (Search v3 §S1, PRD-045 FR2,
 * RFC-107 §5): the original #671 four (Since, Top‑k, Doc types, More) plus Topic
 * contains and Speaker contains from the retired Explore surface, both server-side
 * on /api/search. A downstream build adds its chips after these (`searchFilterChips`).
 */
import { computed } from 'vue'
import { useSearchStore } from '../../stores/search'
import { useShellStore } from '../../stores/shell'
import DateChip from '../shared/DateChip.vue'
import SearchTopKChip from './chips/SearchTopKChip.vue'
import SearchDocTypesChip from './chips/SearchDocTypesChip.vue'
import SearchTypeChip from './chips/SearchTypeChip.vue'
import SearchMoreChip from './chips/SearchMoreChip.vue'
import SearchTopicChip from './chips/SearchTopicChip.vue'
import SearchSpeakerChip from './chips/SearchSpeakerChip.vue'
import AudienceChip from '../shared/AudienceChip.vue'
import SearchEpisodeChip from './chips/SearchEpisodeChip.vue'
import { searchFilterChips } from '../../extensions'

defineProps<{
  /** When false, chip popovers/inputs are visually disabled. */
  enabled: boolean
  /** Tooltip applied to disabled chips. */
  disabledTitle?: string
}>()

const emit = defineEmits<{
  'open-more': []
}>()

const search = useSearchStore()
const shell = useShellStore()

const sinceModel = computed({
  get: () => search.filters.since ?? '',
  set: (v: string) => {
    search.filters.since = v
  },
})

// Like the Type chip, the audience changes which hits exist at all, so a shown result list would
// be stale until Search is pressed again.
async function chooseAudience(v: typeof search.filters.audience): Promise<void> {
  if (v === search.filters.audience) return
  search.filters.audience = v
  if (search.query.trim() && shell.corpusPath?.trim()) {
    await search.runSearch(shell.corpusPath)
  }
}
</script>

<template>
  <div
    class="flex flex-wrap items-center gap-1.5"
    role="region"
    aria-label="Search filters"
    data-testid="search-filter-bar"
    :title="enabled ? undefined : disabledTitle"
  >
    <div :class="enabled ? '' : 'pointer-events-none opacity-50'">
      <DateChip
        v-model="sinceModel"
        label="Since"
        chip-testid="search-chip-since"
        popover-testid="search-popover-since"
      />
    </div>
    <div :class="enabled ? '' : 'pointer-events-none opacity-50'">
      <SearchTopKChip />
    </div>
    <div :class="enabled ? '' : 'pointer-events-none opacity-50'">
      <SearchDocTypesChip />
    </div>
    <div v-if="shell.hasNews || shell.extensionTypes.some((t) => t.searchable)" :class="enabled ? '' : 'pointer-events-none opacity-50'">
      <SearchTypeChip />
    </div>
    <div :class="enabled ? '' : 'pointer-events-none opacity-50'">
      <SearchTopicChip />
    </div>
    <div :class="enabled ? '' : 'pointer-events-none opacity-50'">
      <SearchSpeakerChip />
    </div>
    <div :class="enabled ? '' : 'pointer-events-none opacity-50'">
      <AudienceChip
        :model-value="search.filters.audience"
        testid="search-chip-audience"
        @update:model-value="chooseAudience"
      />
    </div>
    <div
      v-for="chip in searchFilterChips.list()"
      :key="chip.id"
      :class="enabled ? '' : 'pointer-events-none opacity-50'"
    >
      <component :is="chip.component" />
    </div>
    <SearchEpisodeChip />
    <div :class="enabled ? '' : 'pointer-events-none opacity-50'">
      <SearchMoreChip @open="emit('open-more')" />
    </div>
  </div>
</template>
