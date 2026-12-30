<script setup lang="ts">
/**
 * LibraryTab (UXS-015 / RFC-104; UXS-019) — the Library tab: a source, then a view of it.
 *
 * The top row picks the source, **Podcasts**, **News** or an extension's catalogued type
 * (``shell.libraryMode``); it shows only when the corpus holds more than podcasts. The row below picks the source's view: Podcasts has **Shows**
 * (``ShowsBrowse``) and **Episodes** (``LibraryView``, UXS-003); News has **Publishers**
 * (``NewsPublishersView``) and **Articles** (``LibraryNewsList``).
 *
 * The Podcasts view is a Pinia store with USERPREFS-1 write-through, so the choice syncs across
 * devices (stores/libraryViewMode.ts). The source and the News view live in the shell store, so
 * another surface (the Digest's news band, an article, a news search row) can open News.
 */
import { computed, watch } from 'vue'
import ShowsBrowse from './ShowsBrowse.vue'
import LibraryView from './LibraryView.vue'
import LibraryNewsList from './LibraryNewsList.vue'
import LibraryTypeList from './LibraryTypeList.vue'
import NewsPublishersView from './NewsPublishersView.vue'
import { useLibraryViewModeStore } from '../../stores/libraryViewMode'
import { useShellStore } from '../../stores/shell'

const emit = defineEmits<{
  'focus-search': [
    payload: { feed: string; query: string; since?: string; feedDisplayTitle?: string },
  ]
  'switch-main-tab': [tab: 'digest' | 'library' | 'graph' | 'dashboard']
}>()

const shell = useShellStore()
const libraryViewMode = useLibraryViewModeStore()
const mode = computed({
  get: () => libraryViewMode.mode,
  set: (v) => libraryViewMode.setMode(v),
})

const sources = computed(() => [
  { key: 'podcasts', label: 'Podcasts' },
  ...(shell.hasNews ? [{ key: 'news', label: 'News' }] : []),
  ...shell.extensionTypes
    .filter((t) => t.catalogued)
    .map((t) => ({ key: t.name, label: t.label })),
])
/** A source only while the corpus holds it: a corpus without it is back on Podcasts. */
const source = computed(() =>
  sources.value.some((s) => s.key === shell.libraryMode) ? shell.libraryMode : 'podcasts',
)
watch(
  () => sources.value.map((s) => s.key).join(),
  () => {
    shell.libraryMode = source.value
  },
)
const PODCAST_VIEWS = [
  { key: 'shows', label: 'Shows' },
  { key: 'episodes', label: 'Episodes' },
] as const
const NEWS_VIEWS = [
  { key: 'publishers', label: 'Publishers' },
  { key: 'articles', label: 'Articles' },
] as const

const viewButton =
  'rounded px-2 py-1 outline-none focus-visible:ring-2 focus-visible:ring-primary'
</script>

<template>
  <div class="flex h-full min-h-0 flex-col">
    <div class="flex shrink-0 flex-col gap-1 border-b border-default px-3 py-1.5">
      <div
        v-if="sources.length > 1"
        class="flex flex-wrap items-center gap-1"
        role="tablist"
        aria-label="Library source"
        data-testid="library-mode"
      >
        <button
          v-for="s in sources"
          :key="s.key"
          type="button"
          role="tab"
          :aria-selected="source === s.key"
          class="rounded border px-2.5 py-1 text-xs font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
          :class="source === s.key ? 'border-border bg-overlay-2 text-surface-foreground' : 'border-transparent text-muted hover:bg-overlay'"
          :data-testid="`library-mode-${s.key}`"
          @click="shell.libraryMode = s.key"
        >
          {{ s.label }}
        </button>
      </div>
      <div
        v-if="source === 'podcasts'"
        class="inline-flex self-start rounded bg-overlay p-0.5 text-xs font-semibold"
        role="group"
        aria-label="Library view mode"
      >
        <button
          v-for="v in PODCAST_VIEWS"
          :key="v.key"
          type="button"
          :data-testid="`library-mode-${v.key}`"
          :aria-pressed="mode === v.key"
          :class="[viewButton, mode === v.key ? 'bg-overlay-2 text-primary' : 'text-muted']"
          @click="mode = v.key"
        >
          {{ v.label }}
        </button>
      </div>
      <div
        v-else-if="source === 'news'"
        class="inline-flex self-start rounded bg-overlay p-0.5 text-xs font-semibold"
        role="group"
        aria-label="News view"
      >
        <button
          v-for="v in NEWS_VIEWS"
          :key="v.key"
          type="button"
          :data-testid="`library-view-${v.key}`"
          :aria-pressed="shell.libraryNewsView === v.key"
          :class="[viewButton, shell.libraryNewsView === v.key ? 'bg-overlay-2 text-primary' : 'text-muted']"
          @click="shell.libraryNewsView = v.key"
        >
          {{ v.label }}
        </button>
      </div>
    </div>
    <div class="flex min-h-0 flex-1 flex-col">
      <keep-alive>
        <ShowsBrowse v-if="source === 'podcasts' && mode === 'shows'" />
        <LibraryView
          v-else-if="source === 'podcasts'"
          class="h-full"
          @switch-main-tab="emit('switch-main-tab', $event)"
          @focus-search="emit('focus-search', $event)"
        />
        <NewsPublishersView v-else-if="source === 'news' && shell.libraryNewsView === 'publishers'" />
        <LibraryNewsList v-else-if="source === 'news'" class="p-3" />
        <LibraryTypeList v-else :key="source" :content-type="source" class="p-3" />
      </keep-alive>
    </div>
  </div>
</template>
