<script setup lang="ts">
/**
 * One catalogued item's stored text, a page at a time, beside its insights with their quotes and
 * the entities it names. A quote leads to its place in the text. A type that does not show its text
 * (the server's rule) still shows the rest.
 */
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import {
  fetchItemDocument,
  type DocumentQuote,
  type DocumentSegment,
  type ItemDocumentResponse,
} from '../../api/itemDocumentApi'
import { useShellStore } from '../../stores/shell'
import { useSubjectStore } from '../../stores/subject'
import { markSegment } from '../../utils/quoteMarks'
import { StaleGeneration } from '../../utils/staleGeneration'
import { web } from '../../utils/webLink'

const PAGE = 100
/** Segments kept above the one gone to, so it is read in its context. */
const LEAD = 10

const props = defineProps<{ metadataPath: string; passage?: string | null }>()
const emit = defineEmits<{ 'open-entity': [] }>()

const shell = useShellStore()
const subject = useSubjectStore()

const doc = ref<ItemDocumentResponse | null>(null)
const segments = ref<DocumentSegment[]>([])
const kind = ref<string | undefined>(undefined)
const active = ref<DocumentQuote | null>(null)
const target = ref<number | null>(null)
const loading = ref(false)
const error = ref<string | null>(null)
/** Narrow screens show one column at a time. */
const pane = ref<'text' | 'notes'>('text')
const body = ref<HTMLElement | null>(null)
const gate = new StaleGeneration()

const first = computed(() => segments.value[0]?.seq ?? 0)
const next = computed(() => (segments.value.at(-1)?.seq ?? -1) + 1)
const hasMore = computed(() => !!doc.value?.text_shown && next.value < doc.value.total_segments)
const hasEarlier = computed(() => !!doc.value?.text_shown && first.value > 0)

async function show(seq: number): Promise<void> {
  await nextTick()
  body.value?.querySelector(`[data-seq="${seq}"]`)?.scrollIntoView({ block: 'center' })
}

async function load(): Promise<void> {
  const seq = gate.bump()
  loading.value = true
  error.value = null
  active.value = null
  target.value = null
  try {
    const got = await fetchItemDocument(shell.corpusPath, props.metadataPath, {
      kind: kind.value,
      limit: PAGE,
      ...(props.passage && !kind.value ? { passage: props.passage } : {}),
    })
    if (gate.isStale(seq)) return
    doc.value = got
    segments.value = got.segments
    target.value = got.target_seq ?? null
    if (target.value != null) await show(target.value)
  } catch (e) {
    if (gate.isStale(seq)) return
    doc.value = null
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (gate.isCurrent(seq)) loading.value = false
  }
}

async function window_(offset: number, limit: number, place: 'replace' | 'before' | 'after') {
  const seq = gate.bump()
  loading.value = true
  error.value = null
  try {
    const got = await fetchItemDocument(shell.corpusPath, props.metadataPath, {
      kind: doc.value?.kind ?? undefined,
      offset,
      limit,
      context: false,
    })
    if (gate.isStale(seq)) return
    if (place === 'before') segments.value = [...got.segments, ...segments.value]
    else if (place === 'after') segments.value = [...segments.value, ...got.segments]
    else segments.value = got.segments
  } catch (e) {
    if (gate.isStale(seq)) return
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (gate.isCurrent(seq)) loading.value = false
  }
}

function more(): Promise<void> {
  return window_(next.value, PAGE, 'after')
}

async function earlier(): Promise<void> {
  const from = Math.max(0, first.value - PAGE)
  const anchor = first.value
  await window_(from, first.value - from, 'before')
  await show(anchor)
}

async function goTo(quote: DocumentQuote): Promise<void> {
  active.value = quote
  target.value = null
  pane.value = 'text'
  if (quote.start_seq < first.value || quote.start_seq >= next.value) {
    await window_(Math.max(0, quote.start_seq - LEAD), PAGE, 'replace')
  }
  await show(quote.start_seq)
}

/** Who said it and where in the document, when the rows say. */
function quoteWhere(quote: DocumentQuote): string {
  return [quote.speaker, quote.section, quote.page != null ? `p. ${quote.page}` : null]
    .filter(Boolean)
    .join(' · ')
}

function openEntity(id: string, label: string): void {
  subject.focusEntity(id, { uiTitle: label })
  emit('open-entity')
}

function chooseKind(k: string): void {
  kind.value = k
  void load()
}

onMounted(() => void load())
watch(
  () => [props.metadataPath, props.passage],
  () => {
    kind.value = undefined
    void load()
  },
)
</script>

<template>
  <div class="flex min-h-0 flex-1 flex-col" data-testid="document-reader">
    <p v-if="error" class="px-4 py-2 text-xs text-danger">{{ error }}</p>
    <p v-if="loading && !doc" class="px-4 py-2 text-xs text-muted">Loading…</p>
    <template v-if="doc">
      <div class="flex shrink-0 gap-1 border-b border-border px-4 py-1 sm:hidden" role="tablist">
        <button
          v-for="p in ['text', 'notes'] as const"
          :key="p"
          type="button"
          role="tab"
          :aria-selected="pane === p"
          class="rounded border px-2 py-1 text-xs"
          :class="pane === p ? 'border-border bg-overlay-2' : 'border-transparent text-muted'"
          :data-testid="`document-pane-${p}`"
          @click="pane = p"
        >
          {{ p === 'text' ? 'Text' : 'Insights and entities' }}
        </button>
      </div>
      <div ref="body" class="flex min-h-0 flex-1">
        <section
          class="min-h-0 min-w-0 flex-1 overflow-y-auto px-4 py-3"
          :class="pane === 'text' ? '' : 'hidden sm:block'"
          aria-label="Text"
          data-testid="document-text"
        >
          <div v-if="(doc.kinds?.length ?? 0) > 1" class="mb-2 flex flex-wrap gap-1">
            <button
              v-for="k in doc.kinds"
              :key="k"
              type="button"
              class="rounded border px-2 py-0.5 text-[11px]"
              :class="doc.kind === k ? 'border-primary text-surface-foreground' : 'border-border text-muted'"
              :aria-pressed="doc.kind === k"
              :data-testid="`document-kind-${k}`"
              @click="chooseKind(k)"
            >
              {{ k }}
            </button>
          </div>
          <div v-if="doc.source_terms || doc.catalogued_as" class="mb-2" data-testid="document-source">
            <p
              v-if="doc.source_terms"
              class="text-xs text-muted"
              data-testid="document-terms"
            >
              From {{ doc.source_terms.name }}. {{ doc.source_terms.licence }}
              <a
                v-if="web(doc.source_terms.url)"
                :href="web(doc.source_terms.url)"
                target="_blank"
                rel="noopener noreferrer"
                class="ml-1 text-primary hover:underline"
                >Its terms</a
              >
            </p>
            <p
              v-if="doc.catalogued_as"
              class="mt-1 text-xs text-muted"
              data-testid="document-catalogued"
            >
              Listed in {{ doc.catalogued_as.dataset }} as “{{ doc.catalogued_as.label }}”.
              <template v-if="doc.catalogued_as.licence">
                Licence of the list: {{ doc.catalogued_as.licence }}.
              </template>
              <template v-if="doc.catalogued_as.credit">{{ doc.catalogued_as.credit }}</template>
            </p>
          </div>
          <p v-if="!doc.text_shown" class="text-sm text-muted" data-testid="document-no-text">
            {{
              doc.text_reason === 'no_document'
                ? 'No text is stored for this item.'
                : 'Studio does not show the text of this content type.'
            }}
            <a
              v-if="doc.link"
              :href="doc.link"
              target="_blank"
              rel="noopener noreferrer"
              class="ml-1 text-primary hover:underline"
              data-testid="document-link"
              >Read it where it was published</a
            >
          </p>
          <template v-else>
            <p class="mb-2 text-[11px] text-muted" data-testid="document-range">
              {{ first + 1 }}–{{ next }} of {{ doc.total_segments }}
            </p>
            <button
              v-if="hasEarlier"
              type="button"
              class="mb-2 text-xs font-medium text-primary hover:underline"
              :disabled="loading"
              data-testid="document-earlier"
              @click="earlier()"
            >
              Load earlier
            </button>
            <p
              v-for="s in segments"
              :key="s.seq"
              class="mb-3 whitespace-pre-wrap break-words text-sm leading-relaxed"
              :class="target === s.seq ? 'rounded border-l-2 border-primary bg-primary/10 pl-2' : ''"
              data-testid="document-segment"
              :data-seq="s.seq"
              :data-target="target === s.seq"
            >
              <span v-if="s.speaker" class="mr-1 font-semibold">{{ s.speaker }}:</span
              ><template v-for="(part, i) in [markSegment(s.text.trimEnd(), s.seq, active)]" :key="i"
                >{{ part.before
                }}<mark v-if="part.marked" class="rounded-sm bg-gi px-0.5 text-gi-foreground">{{
                  part.marked
                }}</mark
                >{{ part.after }}</template
              >
            </p>
            <button
              v-if="hasMore"
              type="button"
              class="text-xs font-medium text-primary hover:underline"
              :disabled="loading"
              data-testid="document-more"
              @click="more()"
            >
              Load more
            </button>
          </template>
        </section>
        <aside
          class="min-h-0 w-full shrink-0 overflow-y-auto border-border px-4 py-3 sm:w-80 sm:border-l"
          :class="pane === 'notes' ? '' : 'hidden sm:block'"
          aria-label="Insights and entities"
          data-testid="document-notes"
        >
          <h3 class="text-[10px] font-semibold uppercase tracking-wide text-muted">Insights</h3>
          <p v-if="doc.insights.length === 0" class="mt-1 text-xs text-muted">None for this item.</p>
          <ul class="mt-1 space-y-3">
            <li v-for="insight in doc.insights" :key="insight.id" class="text-xs leading-relaxed">
              <p class="text-surface-foreground">{{ insight.text }}</p>
              <button
                v-for="(quote, i) in insight.quotes"
                :key="i"
                type="button"
                class="mt-1 block w-full border-l-2 border-border pl-2 text-left text-muted hover:border-primary disabled:hover:border-border"
                :disabled="!doc.text_shown || !quote.in_text"
                data-testid="document-quote"
                @click="goTo(quote)"
              >
                “{{ quote.text }}”
                <span v-if="quoteWhere(quote)" class="block text-[10px]">{{ quoteWhere(quote) }}</span>
              </button>
            </li>
          </ul>
          <h3 class="mt-4 text-[10px] font-semibold uppercase tracking-wide text-muted">Entities</h3>
          <p v-if="doc.entities.length === 0" class="mt-1 text-xs text-muted">None for this item.</p>
          <ul class="mt-1 flex flex-wrap gap-1">
            <li v-for="e in doc.entities" :key="e.id">
              <button
                type="button"
                class="rounded border border-border px-2 py-0.5 text-[11px] hover:bg-overlay"
                data-testid="document-entity"
                @click="openEntity(e.id, e.label)"
              >
                {{ e.label }}
              </button>
            </li>
          </ul>
        </aside>
      </div>
    </template>
  </div>
</template>
