<script setup lang="ts">
/** The way in is an event, such as an attack or a shortage; the facts it rests on are the second view, not the first. */
import { ref } from 'vue'

import FactsView from '../facts/FactsView.vue'
import AssetsView from './AssetsView.vue'
import AttacksView from './AttacksView.vue'
import MapView from './MapView.vue'

const emit = defineEmits<{ 'go-graph': [id: string] }>()
const view = ref<'attacks' | 'assets' | 'map' | 'facts'>('attacks')
const VIEWS = [
  { id: 'attacks', label: 'Events' },
  { id: 'assets', label: 'My assets' },
  { id: 'map', label: 'Map' },
  { id: 'facts', label: 'All facts' },
] as const
</script>

<template>
  <div class="flex h-full min-h-0 flex-col gap-3" data-testid="risks-view">
    <div class="flex shrink-0 gap-1 self-start rounded border border-border bg-elevated p-0.5 text-xs">
      <button
        v-for="v in VIEWS"
        :key="v.id"
        type="button"
        class="rounded px-3 py-1"
        :class="view === v.id ? 'bg-primary text-primary-foreground' : 'hover:bg-overlay'"
        :aria-pressed="view === v.id"
        :data-testid="`risks-${v.id}`"
        @click="view = v.id"
      >
        {{ v.label }}
      </button>
    </div>
    <keep-alive>
      <AttacksView v-if="view === 'attacks'" @go-graph="emit('go-graph', $event)" @go-assets="view = 'assets'" />
    </keep-alive>
    <AssetsView v-if="view === 'assets'" />
    <MapView v-if="view === 'map'" @go-assets="view = 'assets'" />
    <div v-if="view === 'facts'" class="min-h-0 flex-1 overflow-y-auto">
      <FactsView @go-graph="emit('go-graph', $event)" />
    </div>
  </div>
</template>
