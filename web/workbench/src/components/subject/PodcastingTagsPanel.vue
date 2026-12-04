<script setup lang="ts">
/**
 * RFC-136 — a show's Podcasting 2.0 tags, for the operator to look at: what the channel declares
 * (typed), how many of the show's episodes carry each item tag, and every element as the feed
 * gave it. Read-only over ``GET /api/corpus/feeds`` (``podcast_ns``, ``podcast_ns_episode_tags``).
 */
import { computed } from 'vue'
import type { CorpusFeedItem, PodcastNsElement } from '../../api/corpusLibraryApi'

const props = defineProps<{ feed: CorpusFeedItem }>()

const fields = computed<Record<string, unknown>>(() => props.feed.podcast_ns?.fields ?? {})
const elements = computed<PodcastNsElement[]>(() => props.feed.podcast_ns?.elements ?? [])
const episodeTags = computed(() =>
  Object.entries(props.feed.podcast_ns_episode_tags ?? {}).sort((a, b) => b[1] - a[1]),
)
const hasAny = computed(() => elements.value.length > 0 || episodeTags.value.length > 0)

/** One readable line per typed field; lists of objects as one line each. */
const rows = computed(() => {
  const out: { key: string; lines: string[] }[] = []
  for (const [key, value] of Object.entries(fields.value)) {
    const lines = (Array.isArray(value) ? value : [value]).map(describe).filter((l) => l)
    if (lines.length) out.push({ key, lines })
  }
  return out
})

function describe(value: unknown): string {
  if (value === null || value === undefined) return ''
  if (typeof value !== 'object') return String(value)
  return Object.entries(value as Record<string, unknown>)
    .filter(([, v]) => v !== null && v !== undefined && v !== '')
    .map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : String(v)}`)
    .join(' · ')
}

function line(el: PodcastNsElement): string {
  const attrs = Object.entries(el.attrs ?? {}).map(([k, v]) => ` ${k}="${v}"`).join('')
  const kids = el.children?.length ? ` (+${el.children.length} children)` : ''
  return `<podcast:${el.tag}${attrs}>${el.text ?? ''}${kids}`
}
</script>

<template>
  <section class="mt-3 min-w-0" data-testid="podcast-ns-panel">
    <h3 class="mb-1 text-[10px] font-semibold uppercase tracking-wider text-muted">Podcasting 2.0</h3>
    <p v-if="!hasAny" class="text-[11px] text-muted" data-testid="podcast-ns-none">
      No Podcasting 2.0 tags stored for this show: the feed declares none, or it has not been read
      since capture began.
    </p>
    <template v-else>
      <dl v-if="rows.length" class="space-y-1" data-testid="podcast-ns-fields">
        <div v-for="r in rows" :key="r.key" class="min-w-0">
          <dt class="text-[10px] font-medium text-gi/90">{{ r.key }}</dt>
          <dd
            v-for="(line, i) in r.lines"
            :key="i"
            class="break-words text-[11px] leading-snug text-surface-foreground"
          >
            {{ line }}
          </dd>
        </div>
      </dl>
      <div v-if="episodeTags.length" class="mt-2" data-testid="podcast-ns-episode-tags">
        <p class="text-[10px] font-medium text-gi/90">Episode tags (episodes carrying each)</p>
        <ul class="mt-0.5 flex flex-wrap gap-1">
          <li
            v-for="[tag, n] in episodeTags"
            :key="tag"
            class="rounded border border-border px-1.5 py-0.5 text-[10px] text-muted"
          >
            {{ tag }} · {{ n }} of {{ feed.episode_count }}
          </li>
        </ul>
      </div>
      <details v-if="elements.length" class="mt-2" data-testid="podcast-ns-elements">
        <summary class="cursor-pointer text-[10px] text-muted">
          Channel elements as the feed gave them ({{ elements.length }})
        </summary>
        <ul class="mt-1 space-y-0.5">
          <li
            v-for="(el, i) in elements"
            :key="i"
            class="break-all font-mono text-[10px] leading-snug text-muted"
          >
            {{ line(el) }}
          </li>
        </ul>
      </details>
    </template>
  </section>
</template>
