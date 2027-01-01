<script setup lang="ts">
/** The Risks tab: a host for the views that modules register on it. The way in is an event, such as an attack or a
 * shortage; the facts it rests on are a later view, not the first. */
import { computed, ref } from 'vue'

import { tabViews, type TabView } from '../../extensions'

const emit = defineEmits<{ 'go-graph': [id: string] }>()
const views = computed(() => tabViews.list().filter((v) => v.tab === 'risks'))
const chosen = ref<string | null>(null)
const view = computed(() => views.value.find((v) => v.id === chosen.value) ?? views.value[0] ?? null)

/** A scrolling box for a view that asks for one; otherwise no box of its own in the layout. */
function box(v: TabView): string {
  return v.scrolls ? 'min-h-0 flex-1 overflow-y-auto' : 'contents'
}

/** A view asks for another one by its id. A view that no module registered is not opened. */
function open(id: string): void {
  if (views.value.some((v) => v.id === id)) chosen.value = id
}
</script>

<template>
  <div class="flex h-full min-h-0 flex-col gap-3" data-testid="risks-view">
    <div class="flex shrink-0 gap-1 self-start rounded border border-border bg-elevated p-0.5 text-xs">
      <button
        v-for="v in views"
        :key="v.id"
        type="button"
        class="rounded px-3 py-1"
        :class="view?.id === v.id ? 'bg-primary text-primary-foreground' : 'hover:bg-overlay'"
        :aria-pressed="view?.id === v.id"
        :data-testid="`risks-${v.id}`"
        @click="open(v.id)"
      >
        {{ v.label }}
      </button>
    </div>
    <template v-for="v in views" :key="v.id">
      <!-- A kept view's box stays, hidden, so that the view inside keeps its state. -->
      <div v-if="v.keepAlive" v-show="view?.id === v.id" :class="box(v)">
        <keep-alive>
          <component
            :is="v.component"
            v-if="view?.id === v.id"
            @go-graph="emit('go-graph', $event)"
            @go-view="open"
          />
        </keep-alive>
      </div>
      <div v-else-if="view?.id === v.id" :class="box(v)">
        <component :is="v.component" @go-graph="emit('go-graph', $event)" @go-view="open" />
      </div>
    </template>
  </div>
</template>
