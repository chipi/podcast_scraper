<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { FeedApiEntry } from '../../api/feedsApi'
import {
  buildFeedEntry,
  FEED_ADVANCED_FIELDS,
  NEWS_FIELDS,
  PODCAST_ONLY_FIELD_KEYS,
  splitFeedEntry,
  type EpisodeOrder,
  type FeedAdvancedFieldDef,
  type FeedMustFields,
  type NewsFieldDef,
} from '../../utils/feedOverrides'
import CollapsibleSection from '../shared/CollapsibleSection.vue'

/**
 * Per-feed override editor (#694) — the drill-in shown when an operator
 * "Configure"s a feed row. The five selection-controlling fields are structured
 * inputs; rarer tuning is a grouped Advanced block (also structured inputs), and
 * any keys the editor doesn't model round-trip through a raw-JSON escape hatch.
 * Save semantics live in `utils/feedOverrides.ts` (empty = inherit; collapse to
 * a bare URL when clean; preserve unknown keys).
 *
 * A news source (UXS-019) gets its ``news:`` block as fields, and the podcast-only fields are
 * hidden unless the entry sets one, so no saved value is out of sight.
 */
const props = withDefaults(
  defineProps<{
    entry: FeedApiEntry
    globalMaxEpisodes?: number | null
    /** Names from GET /api/operator-config → available_profiles. A dropdown, not free text:
     *  an unknown name is rejected server-side (#1872), so offering only real ones keeps the
     *  operator out of a 400 they cannot diagnose from the feed editor. */
    availableProfiles?: string[]
    /** The corpus-wide profile, shown as what "Inherit" actually means. */
    globalProfile?: string | null
    /** Registered content types (GET /api/feeds ``content_types``; UXS-019): what a source is. */
    contentTypeOptions?: { name: string; default_transport: string; source_kind?: string }[]
    /** Registered transports (GET /api/feeds ``transports``): how a source lists its items. */
    transports?: string[]
    busy?: boolean
  }>(),
  {
    globalMaxEpisodes: null,
    availableProfiles: () => [],
    globalProfile: null,
    contentTypeOptions: () => [],
    transports: () => [],
    busy: false,
  },
)

/** A podcast is the default type and is written as no ``content_type`` at all. */
const PODCAST = 'podcast_episode'
const TYPE_LABELS: Record<string, string> = { podcast_episode: 'Podcast', news_article: 'News' }
function typeLabel(name: string): string {
  return TYPE_LABELS[name] ?? name
}
const contentType = ref('')
const transport = ref('')
/** Shown when the server registers more than one type, or the entry already names one. */
const showSourceKind = computed(
  () =>
    props.contentTypeOptions.filter((t) => t.name !== PODCAST).length > 0 ||
    !!contentType.value ||
    !!transport.value,
)
const defaultTransport = computed(() => {
  const name = contentType.value || PODCAST
  return props.contentTypeOptions.find((t) => t.name === name)?.default_transport ?? ''
})

const emit = defineEmits<{ save: [FeedApiEntry]; back: [] }>()

const urlKey = ref<'url' | 'rss'>('url')
const url = ref('')
/** Carried through unchanged (RFC-138): Publish and Unpublish change it, not this editor. */
const audience = ref<'public' | 'review' | undefined>(undefined)
const maxEpisodesStr = ref('')
const profile = ref('')
const episodeOrder = ref<'' | EpisodeOrder>('')
const offsetStr = ref('')
const since = ref('')
const until = ref('')
/** Advanced field values keyed by field key; all held as strings (bool = ''/'true'/'false'). */
const advancedValues = ref<Record<string, string>>({})
const unknownText = ref('')
const error = ref<string | null>(null)
/** ``news:`` field values keyed by field key, as strings (bool = ''/'true'/'false'). */
const newsValues = ref<Record<string, string>>({})
/** ``news:`` keys the form doesn't model (a newer server's), kept as they are. */
const newsUnknown = ref<Record<string, unknown>>({})

const isNews = computed(() => contentType.value === 'news_article')
const podcastValues = computed<Record<string, string>>(() => ({
  max_episodes: maxEpisodesStr.value,
  episode_order: episodeOrder.value,
  episode_offset: offsetStr.value,
  episode_since: since.value,
  episode_until: until.value,
  use_publisher_transcripts: advancedValues.value.use_publisher_transcripts ?? '',
}))
/** A podcast-only field shows for a podcast, or for a news source that sets it. */
function showField(key: string): boolean {
  if (!isNews.value || !(PODCAST_ONLY_FIELD_KEYS as readonly string[]).includes(key)) return true
  return String(podcastValues.value[key] ?? '').trim() !== ''
}

const newsGroups = computed(() => {
  const groups: { group: string; fields: NewsFieldDef[] }[] = []
  for (const f of NEWS_FIELDS) {
    let g = groups.find((x) => x.group === f.group)
    if (!g) {
      g = { group: f.group, fields: [] }
      groups.push(g)
    }
    g.fields.push(f)
  }
  return groups
})

const advancedGroups = computed(() => {
  const groups: { group: string; fields: FeedAdvancedFieldDef[] }[] = []
  for (const f of FEED_ADVANCED_FIELDS.filter((x) => showField(x.key))) {
    let g = groups.find((x) => x.group === f.group)
    if (!g) {
      g = { group: f.group, fields: [] }
      groups.push(g)
    }
    g.fields.push(f)
  }
  return groups
})

const advancedActiveCount = computed(
  () => Object.values(advancedValues.value).filter((v) => v !== '').length,
)

watch(
  () => props.entry,
  (entry) => {
    const s = splitFeedEntry(entry)
    urlKey.value = s.urlKey
    url.value = s.url
    audience.value = s.audience
    maxEpisodesStr.value = s.must.max_episodes != null ? String(s.must.max_episodes) : ''
    profile.value = s.must.profile ?? ''
    contentType.value = s.must.content_type && s.must.content_type !== PODCAST ? s.must.content_type : ''
    transport.value = s.must.transport ?? ''
    episodeOrder.value = s.must.episode_order ?? ''
    offsetStr.value = s.must.episode_offset != null ? String(s.must.episode_offset) : ''
    since.value = s.must.episode_since ?? ''
    until.value = s.must.episode_until ?? ''
    const av: Record<string, string> = {}
    for (const f of FEED_ADVANCED_FIELDS) {
      const raw = s.advanced[f.key]
      if (raw === undefined) {
        av[f.key] = ''
      } else if (f.type === 'bool') {
        av[f.key] = raw ? 'true' : 'false'
      } else {
        av[f.key] = String(raw)
      }
    }
    advancedValues.value = av
    const nv: Record<string, string> = {}
    const nu: Record<string, unknown> = { ...(s.news ?? {}) }
    for (const f of NEWS_FIELDS) {
      const raw = nu[f.key]
      delete nu[f.key]
      if (raw === undefined || raw === null) nv[f.key] = ''
      else if (f.type === 'bool') nv[f.key] = raw ? 'true' : 'false'
      else nv[f.key] = String(raw)
    }
    newsValues.value = nv
    newsUnknown.value = nu
    unknownText.value = Object.keys(s.extras).length ? JSON.stringify(s.extras, null, 2) : ''
    error.value = null
  },
  { immediate: true },
)

const maxEpisodesOverridesDefault = computed(
  () => String(maxEpisodesStr.value ?? '').trim() !== '',
)

function parseIntField(raw: string, min: number, label: string): number | null | undefined {
  const t = String(raw ?? '').trim()
  if (t === '') return undefined
  const n = Number(t)
  if (!Number.isInteger(n) || n < min) {
    error.value = `${label} must be an integer ≥ ${min}.`
    return null
  }
  return n
}

/** Coerce one advanced field's string into a typed value; null = invalid. */
function coerceAdvanced(field: FeedAdvancedFieldDef, raw: string): unknown | null | undefined {
  const t = String(raw ?? '').trim()
  if (t === '') return undefined
  if (field.type === 'bool') return t === 'true'
  if (field.type === 'string') return t
  const n = Number(t)
  if (!Number.isFinite(n) || (field.type === 'int' && !Number.isInteger(n)) || n < 0) {
    error.value = `${field.label} must be a ${field.type === 'int' ? 'non-negative integer' : 'non-negative number'}.`
    return null
  }
  return n
}

function onSave(): void {
  error.value = null

  const maxEp = parseIntField(maxEpisodesStr.value, 1, 'Max episodes')
  if (maxEp === null) return
  const offset = parseIntField(offsetStr.value, 0, 'Episode offset')
  if (offset === null) return

  const advanced: Record<string, unknown> = {}
  for (const f of FEED_ADVANCED_FIELDS) {
    const v = coerceAdvanced(f, advancedValues.value[f.key] ?? '')
    if (v === null) return
    if (v !== undefined) advanced[f.key] = v
  }

  let unknown: Record<string, unknown> = {}
  const rawUnknown = unknownText.value.trim()
  if (rawUnknown !== '' && rawUnknown !== '{}') {
    let parsed: unknown
    try {
      parsed = JSON.parse(rawUnknown)
    } catch {
      error.value = 'Other fields must be valid JSON.'
      return
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      error.value = 'Other fields must be a JSON object.'
      return
    }
    unknown = parsed as Record<string, unknown>
  }

  const must: FeedMustFields = {}
  if (contentType.value) must.content_type = contentType.value
  if (transport.value) must.transport = transport.value
  if (maxEp != null) must.max_episodes = maxEp
  if (profile.value) must.profile = profile.value
  if (episodeOrder.value) must.episode_order = episodeOrder.value
  if (offset != null) must.episode_offset = offset
  if (since.value.trim()) must.episode_since = since.value.trim()
  if (until.value.trim()) must.episode_until = until.value.trim()

  const news = collectNews()
  if (news === null) return

  // Advanced wins over any same-named unknown key (shouldn't overlap, but be safe).
  emit(
    'save',
    buildFeedEntry(
      urlKey.value,
      url.value,
      must,
      { ...unknown, ...advanced },
      news,
      audience.value,
    ),
  )
}

/** The ``news:`` block from the fields: empty = absent (the server's default); null = invalid. */
function collectNews(): Record<string, unknown> | null {
  const news: Record<string, unknown> = { ...newsUnknown.value }
  for (const f of NEWS_FIELDS) {
    const t = String(newsValues.value[f.key] ?? '').trim()
    if (t === '') continue
    if (f.type === 'bool') {
      news[f.key] = t === 'true'
    } else if (f.type === 'int') {
      const n = Number(t)
      if (!Number.isInteger(n) || n < 1 || n > 500) {
        error.value = `${f.label} must be a whole number from 1 to 500.`
        return null
      }
      news[f.key] = n
    } else if (f.key === 'api_key_env' && !/^[A-Z][A-Z0-9_]*$/.test(t)) {
      error.value = `${f.label} must be an environment variable name (A-Z, 0-9, _).`
      return null
    } else {
      news[f.key] = t
    }
  }
  return news
}
</script>

<template>
  <div
    class="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto overscroll-contain"
    data-testid="feed-override-editor"
  >
    <div class="flex shrink-0 items-center gap-2">
      <button
        type="button"
        class="rounded border border-border px-2 py-0.5 text-[10px] hover:bg-overlay"
        data-testid="feed-override-back"
        @click="emit('back')"
      >
        ← Feeds
      </button>
      <span
        class="min-w-0 flex-1 truncate font-mono text-[11px] text-surface-foreground"
        data-testid="feed-override-url"
        :title="url"
      >{{ url }}</span>
    </div>

    <p class="shrink-0 text-[10px] text-muted leading-snug">
      Per-feed overrides win over the <strong class="text-surface-foreground">viewer_operator.yaml</strong>
      defaults. Leave a field blank to inherit the global value.
    </p>

    <div class="grid shrink-0 grid-cols-2 gap-2">
      <label v-if="showField('max_episodes')" class="flex flex-col gap-0.5 text-[10px] text-muted">
        <span>Max episodes</span>
        <input
          v-model="maxEpisodesStr"
          type="number"
          min="1"
          inputmode="numeric"
          class="rounded border border-border bg-elevated px-2 py-1 text-[11px] text-elevated-foreground"
          data-testid="feed-override-max-episodes"
          placeholder="inherit"
        >
        <span
          v-if="maxEpisodesOverridesDefault"
          class="text-[9px] text-warning"
          data-testid="feed-override-maxep-hint"
        >{{
          globalMaxEpisodes != null
            ? `overriding viewer_operator default = ${globalMaxEpisodes}`
            : 'overrides viewer_operator default'
        }}</span>
      </label>

      <template v-if="showSourceKind">
        <label class="flex flex-col gap-0.5 text-[10px] text-muted">
          <span>Content type</span>
          <select
            v-model="contentType"
            class="rounded border border-border bg-elevated px-2 py-1 text-[11px] text-elevated-foreground"
            data-testid="feed-override-content-type"
          >
            <option value="">Podcast (default)</option>
            <option
              v-for="t in contentTypeOptions.filter((o) => o.name !== PODCAST)"
              :key="t.name"
              :value="t.name"
            >
              {{ typeLabel(t.name) }}
            </option>
          </select>
          <span class="text-[9px] text-muted">What this source's items are.</span>
        </label>
        <label class="flex flex-col gap-0.5 text-[10px] text-muted">
          <span>Transport</span>
          <select
            v-model="transport"
            class="rounded border border-border bg-elevated px-2 py-1 text-[11px] text-elevated-foreground"
            data-testid="feed-override-transport"
          >
            <option value="">Default{{ defaultTransport ? ` (${defaultTransport})` : '' }}</option>
            <option v-for="t in transports" :key="t" :value="t">{{ t }}</option>
          </select>
          <span class="text-[9px] text-muted">How the source lists its items.</span>
        </label>
      </template>

      <label class="flex flex-col gap-0.5 text-[10px] text-muted">
        <span>Profile</span>
        <select
          v-model="profile"
          class="rounded border border-border bg-elevated px-2 py-1 text-[11px] text-elevated-foreground"
          data-testid="feed-override-profile"
        >
          <option value="">
            Inherit{{ globalProfile ? ` (${globalProfile})` : '' }}
          </option>
          <option v-for="p in availableProfiles" :key="p" :value="p">
            {{ p }}
          </option>
        </select>
        <span class="text-[9px] text-muted">Overrides the corpus profile for this feed only.</span>
      </label>

      <label v-if="showField('episode_order')" class="flex flex-col gap-0.5 text-[10px] text-muted">
        <span>Episode order</span>
        <select
          v-model="episodeOrder"
          class="rounded border border-border bg-elevated px-2 py-1 text-[11px] text-elevated-foreground"
          data-testid="feed-override-order"
        >
          <option value="">
            Inherit
          </option>
          <option value="newest">
            Newest first
          </option>
          <option value="oldest">
            Oldest first
          </option>
        </select>
      </label>

      <label v-if="showField('episode_offset')" class="flex flex-col gap-0.5 text-[10px] text-muted">
        <span>Episode offset</span>
        <input
          v-model="offsetStr"
          type="number"
          min="0"
          inputmode="numeric"
          class="rounded border border-border bg-elevated px-2 py-1 text-[11px] text-elevated-foreground"
          data-testid="feed-override-offset"
          placeholder="inherit"
        >
      </label>

      <div v-if="showField('episode_since') || showField('episode_until')" class="flex flex-col gap-0.5">
        <label v-if="showField('episode_since')" class="flex flex-col gap-0.5 text-[10px] text-muted">
          <span>Episode since</span>
          <input
            v-model="since"
            type="date"
            class="rounded border border-border bg-elevated px-2 py-1 text-[11px] text-elevated-foreground"
            data-testid="feed-override-since"
          >
        </label>
        <label v-if="showField('episode_until')" class="flex flex-col gap-0.5 text-[10px] text-muted">
          <span>Episode until</span>
          <input
            v-model="until"
            type="date"
            class="rounded border border-border bg-elevated px-2 py-1 text-[11px] text-elevated-foreground"
            data-testid="feed-override-until"
          >
        </label>
      </div>
    </div>

    <section
      v-if="isNews || Object.values(newsValues).some((v) => v !== '')"
      class="shrink-0 space-y-2"
      data-testid="feed-override-news"
    >
      <h4 class="text-[10px] font-semibold uppercase tracking-wide text-muted">
        News source
      </h4>
      <fieldset
        v-for="grp in newsGroups"
        :key="grp.group"
        class="rounded border border-border/60 p-1.5"
      >
        <legend class="px-1 text-[9px] font-medium uppercase tracking-wide text-muted">
          {{ grp.group }}
        </legend>
        <div class="grid grid-cols-2 gap-1.5">
          <label
            v-for="f in grp.fields"
            :key="f.key"
            class="flex flex-col gap-0.5 text-[10px] text-muted"
          >
            <span>{{ f.label }}</span>
            <select
              v-if="f.type === 'bool' || f.type === 'choice'"
              v-model="newsValues[f.key]"
              class="rounded border border-border bg-elevated px-1.5 py-0.5 text-[11px] text-elevated-foreground"
              :data-testid="`feed-override-news-${f.key}`"
            >
              <option value="">
                Default{{ f.default ? ` (${f.default})` : '' }}
              </option>
              <template v-if="f.type === 'bool'">
                <option value="true">
                  On
                </option>
                <option value="false">
                  Off
                </option>
              </template>
              <option v-for="o in f.options ?? []" v-else :key="o" :value="o">
                {{ o }}
              </option>
            </select>
            <input
              v-else
              v-model="newsValues[f.key]"
              :type="f.type === 'int' ? 'number' : 'text'"
              :inputmode="f.type === 'int' ? 'numeric' : undefined"
              :min="f.type === 'int' ? 1 : undefined"
              :max="f.type === 'int' ? 500 : undefined"
              :spellcheck="false"
              class="rounded border border-border bg-elevated px-1.5 py-0.5 font-mono text-[11px] text-elevated-foreground"
              :data-testid="`feed-override-news-${f.key}`"
              :placeholder="f.default ? `default ${f.default}` : 'none'"
            >
          </label>
        </div>
      </fieldset>
    </section>

    <CollapsibleSection
      :title="`Advanced${advancedActiveCount ? ` (${advancedActiveCount} set)` : ''}`"
      summary="retry / delay / circuit-breaker / user_agent"
      :default-open="false"
      class="shrink-0"
    >
      <div class="space-y-2">
        <fieldset
          v-for="grp in advancedGroups"
          :key="grp.group"
          class="rounded border border-border/60 p-1.5"
        >
          <legend class="px-1 text-[9px] font-medium uppercase tracking-wide text-muted">
            {{ grp.group }}
          </legend>
          <div class="grid grid-cols-2 gap-1.5">
            <label
              v-for="f in grp.fields"
              :key="f.key"
              class="flex flex-col gap-0.5 text-[10px] text-muted"
            >
              <span>{{ f.label }}</span>
              <select
                v-if="f.type === 'bool'"
                v-model="advancedValues[f.key]"
                class="rounded border border-border bg-elevated px-1.5 py-0.5 text-[11px] text-elevated-foreground"
                :data-testid="`feed-override-adv-${f.key}`"
              >
                <option value="">
                  Inherit
                </option>
                <option value="true">
                  On
                </option>
                <option value="false">
                  Off
                </option>
              </select>
              <input
                v-else
                v-model="advancedValues[f.key]"
                :type="f.type === 'string' ? 'text' : 'number'"
                :inputmode="f.type === 'int' ? 'numeric' : f.type === 'float' ? 'decimal' : undefined"
                class="rounded border border-border bg-elevated px-1.5 py-0.5 text-[11px] text-elevated-foreground"
                :data-testid="`feed-override-adv-${f.key}`"
                placeholder="inherit"
              >
            </label>
          </div>
        </fieldset>

        <label class="flex flex-col gap-0.5 text-[10px] text-muted">
          <span>Other fields (raw JSON)</span>
          <textarea
            v-model="unknownText"
            spellcheck="false"
            rows="3"
            class="w-full resize-y rounded border border-border bg-elevated p-2 font-mono text-[11px] text-elevated-foreground"
            data-testid="feed-override-extras"
            placeholder="{}"
          />
        </label>
      </div>
    </CollapsibleSection>

    <p
      v-if="error"
      class="shrink-0 rounded border border-danger/40 bg-danger/10 px-2 py-1 text-[10px] text-danger"
      data-testid="feed-override-error"
    >
      {{ error }}
    </p>

    <div class="shrink-0 border-t border-border pt-2">
      <button
        type="button"
        class="rounded border border-border px-2 py-1 text-[10px] hover:bg-overlay disabled:opacity-40"
        :disabled="busy"
        data-testid="feed-override-save"
        @click="onSave"
      >
        Save feed overrides
      </button>
    </div>
  </div>
</template>
