<script setup lang="ts">
import { storeToRefs } from 'pinia'
import { ref } from 'vue'
import GraphCanvas from './GraphCanvas.vue'
import HandoffErrorStrip from './HandoffErrorStrip.vue'
import { graphPanels } from '../../extensions'
import { useArtifactsStore } from '../../stores/artifacts'
import { useGraphExpansionStore } from '../../stores/graphExpansion'
import { GRAPH_DEFAULT_EPISODE_CAP } from '../../utils/graphEpisodeSelection'
import { itemNoun } from '../../utils/contentTypes'

const emit = defineEmits<{
  'request-corpus-graph-sync': []
  'request-graph-full-reset': []
}>()

const artifacts = useArtifactsStore()
const graphExpansion = useGraphExpansionStore()
const { truncationLine: graphExpansionTruncationLine } = storeToRefs(graphExpansion)

const graphCanvasRef = ref<InstanceType<typeof GraphCanvas> | null>(null)

defineExpose({
  clearInteractionState: (opts?: { skipRedraw?: boolean }) => {
    graphCanvasRef.value?.clearInteractionState(opts)
  },
})
</script>

<template>
  <div
    class="flex min-h-0 min-h-[280px] flex-1 flex-col overflow-hidden"
    data-testid="graph-tab-panel"
  >
    <HandoffErrorStrip />
    <component
      :is="p.component"
      v-for="p in graphPanels.list().filter((x) => x.region === 'notice')"
      :key="p.id"
    />
    <div
      v-if="graphExpansionTruncationLine"
      class="flex shrink-0 flex-wrap items-start justify-between gap-2 border-b border-border bg-elevated/30 px-2 py-1 text-[10px] leading-snug text-muted"
      data-testid="graph-expansion-truncation-line"
    >
      <span class="min-w-0 flex-1">{{ graphExpansionTruncationLine }}</span>
      <button
        type="button"
        class="shrink-0 rounded border border-border px-1.5 py-0.5 text-[9px] font-medium hover:bg-overlay"
        data-testid="graph-expansion-truncation-dismiss"
        @click="graphExpansion.clearTruncationLine()"
      >
        Dismiss
      </button>
    </div>
    <template v-if="artifacts.displayArtifact">
      <component
        :is="p.component"
        v-for="p in graphPanels.list().filter((x) => x.region === 'above-canvas')"
        :key="p.id"
        class="m-1 shrink-0"
      />
    </template>
    <GraphCanvas
      v-if="artifacts.displayArtifact"
      ref="graphCanvasRef"
      class="min-h-0 flex-1"
      @request-corpus-graph-sync="emit('request-corpus-graph-sync')"
      @request-graph-full-reset="emit('request-graph-full-reset')"
    />
    <div
      v-if="!artifacts.displayArtifact"
      class="flex min-h-[280px] flex-1 items-center justify-center rounded border border-dashed border-border bg-surface p-8 text-sm text-muted"
    >
      <span class="max-w-md text-center">
        With a healthy API, set <strong>Corpus path</strong> and open this tab to auto-load a
        <strong>graph time slice</strong> ({{ GRAPH_DEFAULT_EPISODE_CAP }} {{ itemNoun(2) }} max); or use the status bar <strong>List</strong>
        → <strong>Load into graph</strong> in the <strong>Corpus artifacts</strong> dialog.
        Offline: <strong>Choose files…</strong> on the <strong>status bar</strong>.
      </span>
    </div>
  </div>
</template>
