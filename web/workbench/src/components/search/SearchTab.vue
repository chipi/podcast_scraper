<script setup lang="ts">
/**
 * Query Workspace — Search v3 §S2 + §S4-shell pivot. Full-width main-tab
 * surface that hosts the SearchPanel query UI. The Saved + Recent sidebar
 * moved to the app-level LeftPanel (§S4-shell) so the workspace can use
 * the whole main-tab area for query + results + operator bar + enriched-
 * answer hero (all now on SearchPanel).
 *
 * SearchPanel is the query-surface source of truth; this component is
 * intentionally a thin wrapper.
 */
import KnownThings from './KnownThings.vue'
import SearchPanel from './SearchPanel.vue'

const emit = defineEmits<{
  'go-graph': []
  'open-library-episode': [payload: { metadata_relative_path: string }]
  /**
   * Search v3 §S4a — result-set "On graph" operator; forwarded from
   * SearchPanel. App.vue is the graph handoff site.
   */
  'focus-set': [ids: string[]]
  /** A thing of the reference sources is open: show it on the graph. */
  'open-known': [id: string]
}>()
</script>

<template>
  <section
    class="flex h-full min-h-0 flex-col overflow-hidden p-3"
    data-testid="search-workspace"
    aria-label="Query workspace"
  >
    <KnownThings @open-known="emit('open-known', $event)" />
    <SearchPanel
      class="min-h-0 min-w-0 flex-1"
      @go-graph="emit('go-graph')"
      @open-library-episode="emit('open-library-episode', $event)"
      @focus-set="(ids: string[]) => emit('focus-set', ids)"
    />
  </section>
</template>
