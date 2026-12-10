<script setup lang="ts">
/**
 * The Library's News source, Publishers view (UXS-019): every publisher a shown item names, most
 * items first, from ``GET /api/corpus/news/publishers``. A card opens Articles on that publisher.
 */
import { ref, watch } from 'vue'
import { fetchNewsPublishers, type NewsPublisherCount, type NewsViaCount } from '../../api/newsApi'
import { useShellStore } from '../../stores/shell'
import { formatRelativeShort } from '../../utils/relativeTime'
import { StaleGeneration } from '../../utils/staleGeneration'

const shell = useShellStore()
const publishers = ref<NewsPublisherCount[]>([])
const unattributed = ref(0)
/** Aggregators and the items each surfaced (item 6, D7 a): apart, so the counts above add up. */
const via = ref<NewsViaCount[]>([])
const loading = ref(false)
const error = ref<string | null>(null)
const gate = new StaleGeneration()

async function load(): Promise<void> {
  const root = shell.corpusPath.trim()
  if (!root) {
    publishers.value = []
    unattributed.value = 0
    via.value = []
    return
  }
  const seq = gate.bump()
  loading.value = true
  error.value = null
  try {
    const body = await fetchNewsPublishers(root)
    if (gate.isStale(seq)) return
    publishers.value = body.publishers
    unattributed.value = body.unattributed
    via.value = body.via ?? []
  } catch (e) {
    if (gate.isStale(seq)) return
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (gate.isCurrent(seq)) loading.value = false
  }
}

watch(() => shell.corpusPath, () => void load(), { immediate: true })

function open(id: string): void {
  shell.libraryNewsPublisherId = id
  shell.libraryNewsView = 'articles'
}

function latest(p: NewsPublisherCount): string {
  const when = formatRelativeShort(p.latest_published_at, Date.now())
  return when === '—' ? '' : when
}
</script>

<template>
  <div data-testid="news-publishers-grid" class="h-full min-h-0 overflow-y-auto p-3">
    <p v-if="loading && publishers.length === 0" class="p-2 text-xs text-muted">Loading publishers…</p>
    <p v-else-if="error" class="p-2 text-xs text-danger" data-testid="news-publishers-error">
      {{ error }}
    </p>
    <p
      v-else-if="publishers.length === 0"
      class="p-6 text-center text-sm text-muted"
      data-testid="news-publishers-empty"
    >
      No publishers in this corpus.
    </p>
    <template v-else>
      <ul class="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5">
        <li v-for="p in publishers" :key="p.id">
          <div
            role="button"
            tabindex="0"
            :data-testid="`news-publisher-card-${p.id}`"
            class="group flex w-full flex-col gap-1 rounded-xl border-l-[3px] border-l-news bg-overlay/40 px-3 py-2.5 text-left shadow-sm outline-none ring-1 ring-border/60 transition hover:shadow-md hover:ring-primary/60 focus-visible:ring-2 focus-visible:ring-primary"
            :aria-label="`${p.name}, ${p.items} ${p.items === 1 ? 'article' : 'articles'}`"
            @click="open(p.id)"
            @keydown.enter.prevent="open(p.id)"
            @keydown.space.prevent="open(p.id)"
          >
            <!-- No logo: icon_url is player-api's route, which the corpus API does not serve. -->
            <p
              class="line-clamp-2 text-sm font-semibold leading-snug text-surface-foreground group-hover:text-primary"
              data-testid="news-publisher-name"
            >
              {{ p.name }}
            </p>
            <p v-if="p.domain" class="truncate text-[11px] text-muted">{{ p.domain }}</p>
            <p class="text-[11px] font-medium text-muted" data-testid="news-publisher-count">
              {{ p.items }} {{ p.items === 1 ? 'article' : 'articles' }}<span v-if="latest(p)">
                · latest {{ latest(p) }}</span>
            </p>
          </div>
        </li>
      </ul>
      <p v-if="unattributed" class="px-1 pt-3 text-[11px] text-muted" data-testid="news-publishers-unattributed">
        {{ unattributed }} {{ unattributed === 1 ? 'article names' : 'articles name' }} no publisher; they
        are under Articles, all publishers.
      </p>
      <p v-if="via.length" class="px-1 pt-3 text-[11px] text-muted" data-testid="news-publishers-via">
        Via aggregators, also counted under their publishers above:
        {{ via.map((v) => `${v.name} ${v.items} ${v.items === 1 ? 'article' : 'articles'}`).join(', ') }}.
      </p>
    </template>
  </div>
</template>
