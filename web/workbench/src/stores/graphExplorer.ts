import { defineStore } from 'pinia'
import { ref } from 'vue'
import { utcYmdDaysAgo } from '../utils/localCalendarDate'
import { useCorpusLensStore } from './corpusLens'

// #967 — fcose replaces cose as the force-directed layout (cose froze the canvas at
// scale; fcose seeds spectrally → seconds at thousands of nodes). The other layouts
// are all O(n), so the whole menu stays usable at any graph size.
export type GraphLayoutName = 'fcose' | 'breadthfirst' | 'circle' | 'grid' | 'timeline'

/**
 * Default lower bound (YYYY-MM-DD) for the Graph time lens on first
 * auto-load. Production: ``last 7 days`` to keep the canvas snappy for
 * large corpora. Build-time override via ``VITE_DEFAULT_GRAPH_LENS_DAYS``:
 *   - positive integer N → ``utcYmdDaysAgo(N)``
 *   - ``0`` or ``""`` → ``""`` (= **all time**, no lower bound)
 *
 * Used by stack-test / smoke-test builds where the corpus has fixed
 * fixture dates that must not depend on wall-clock time.
 */
function seedDefaultSinceYmd(): string {
  const raw = (import.meta.env.VITE_DEFAULT_GRAPH_LENS_DAYS as string | undefined)?.trim()
  if (raw === '' || raw === '0') return ''
  if (raw != null) {
    const n = Number(raw)
    if (Number.isFinite(n) && n > 0) return utcYmdDaysAgo(Math.floor(n))
  }
  return utcYmdDaysAgo(7)
}

/**
 * Order for the graph layout cycle control (toolbar / bottom bar).
 * `timeline` is the RFC-080 V3 entry — Episodes spread on the date
 * axis (quantile-mapped); see `cyTimelineLayout.ts`.
 */
export const GRAPH_LAYOUT_CYCLE_ORDER: readonly GraphLayoutName[] = [
  'fcose',
  'breadthfirst',
  'circle',
  'grid',
  'timeline',
] as const

export const useGraphExplorerStore = defineStore('graphExplorer', () => {
  const preferredLayout = ref<GraphLayoutName>('fcose')
  const minimapOpen = ref(false)
  /** Degree histogram bucket id or null = no filter. */
  const activeDegreeBucket = ref<string | null>(null)

  /** Graph tab time lens (independent from Digest/Library ``corpusLens`` after first seed). */
  const sinceYmd = ref('')
  const seeded = ref(false)
  /** True after the user has opened the Graph tab at least once this browser session. */
  const graphTabOpenedThisSession = ref(false)
  /** Last corpus API auto-sync applied the episode cap (pool larger than cap). */
  const lastAutoLoadWasCapped = ref(false)
  /** Episodes the last corpus auto-sync selected (`null` before one). */
  const lastAutoLoadEpisodes = ref<number | null>(null)
  /**
   * Episodes a build added on its own since that auto-sync (Studio's cluster sibling merge): the
   * status line's "related". An episode the operator asked for (an expand, the territory strip,
   * Open in graph) is not counted here, so it reads as loaded (database's ruling, 2026-12-14).
   */
  const relatedEpisodes = ref(0)
  /** Set when an explicit lens choice had no episodes and the sync widened it; else `null`. */
  const lensWidenedNote = ref<string | null>(null)
  /** A lens choice from the status line waits for the corpus sync it asked for. */
  const explicitLensChoicePending = ref(false)
  /**
   * What the canvas drew (nodes whose display is not none, the Episodes among them, connected
   * components of what is drawn), published after each layout pass and Degree change; `null`
   * before a draw. The status line counts these, not the artifact: the Degree filter hides nodes on
   * the canvas only (S7, 2026-12-13). Nodes faded below their zoom count: they are drawn zoomed in.
   */
  const drawnCounts = ref<{ nodes: number; episodes: number; components: number } | null>(null)

  function setDrawnCounts(v: { nodes: number; episodes: number; components: number } | null): void {
    drawnCounts.value = v
  }

  function clearDegreeBucket(): void {
    activeDegreeBucket.value = null
  }

  function toggleDegreeBucket(key: string): void {
    activeDegreeBucket.value = activeDegreeBucket.value === key ? null : key
  }

  function resetForNewArtifact(): void {
    activeDegreeBucket.value = null
  }

  function markGraphTabOpenedOnce(): void {
    if (graphTabOpenedThisSession.value) return
    graphTabOpenedThisSession.value = true
  }

  function seedFromCorpusLensIfNeeded(): void {
    if (seeded.value) return
    const corpus = useCorpusLensStore()
    const s = corpus.sinceYmd?.trim() ?? ''
    sinceYmd.value = s ? s : seedDefaultSinceYmd()
    seeded.value = true
  }

  /**
   * Graph tab “Reset”: same date lower bound as the first auto-sync for this corpus session
   * (Digest/Library corpus lens, else build-time configured default — see
   * ``seedDefaultSinceYmd``).
   */
  function resetSinceYmdToInitialCorpusSeed(): void {
    const corpus = useCorpusLensStore()
    const s = corpus.sinceYmd?.trim() ?? ''
    sinceYmd.value = s ? s : seedDefaultSinceYmd()
    seeded.value = true
  }

  function resetGraphLensForNewCorpus(): void {
    seeded.value = false
    sinceYmd.value = ''
    lastAutoLoadWasCapped.value = false
  }

  function setSinceYmd(next: string): void {
    sinceYmd.value = next.trim()
    seeded.value = true
  }

  function setPresetDays(days: 7 | 30 | 90): void {
    sinceYmd.value = utcYmdDaysAgo(days)
    seeded.value = true
  }

  function setAllTime(): void {
    sinceYmd.value = ''
    seeded.value = true
  }

  function setLastAutoLoadCapped(v: boolean): void {
    lastAutoLoadWasCapped.value = v
  }

  function setLastAutoLoad(v: { capped: boolean; episodes: number }): void {
    lastAutoLoadWasCapped.value = v.capped
    lastAutoLoadEpisodes.value = v.episodes
    relatedEpisodes.value = 0
  }

  /** A build added `n` episodes of its own (see `relatedEpisodes`). */
  function noteRelatedEpisodes(n: number): void {
    if (Number.isFinite(n) && n > 0) relatedEpisodes.value += Math.floor(n)
  }

  function setLensWidenedNote(v: string | null): void {
    lensWidenedNote.value = v
  }

  function markExplicitLensChoice(): void {
    explicitLensChoicePending.value = true
  }

  /** Whether the sync now starting answers a lens choice (then cleared), or is a first visit. */
  function takeExplicitLensChoice(): boolean {
    const v = explicitLensChoicePending.value
    explicitLensChoicePending.value = false
    return v
  }

  /** Advance ``preferredLayout`` to the next algorithm in ``GRAPH_LAYOUT_CYCLE_ORDER``. */
  function cyclePreferredLayout(): GraphLayoutName {
    const order = GRAPH_LAYOUT_CYCLE_ORDER as readonly GraphLayoutName[]
    const cur = preferredLayout.value
    const i = Math.max(0, order.indexOf(cur))
    const next = order[(i + 1) % order.length]!
    preferredLayout.value = next
    return next
  }

  return {
    preferredLayout,
    minimapOpen,
    activeDegreeBucket,
    clearDegreeBucket,
    toggleDegreeBucket,
    resetForNewArtifact,
    sinceYmd,
    seeded,
    graphTabOpenedThisSession,
    lastAutoLoadWasCapped,
    lastAutoLoadEpisodes,
    lensWidenedNote,
    drawnCounts,
    setDrawnCounts,
    markGraphTabOpenedOnce,
    seedFromCorpusLensIfNeeded,
    resetSinceYmdToInitialCorpusSeed,
    resetGraphLensForNewCorpus,
    setSinceYmd,
    setPresetDays,
    setAllTime,
    setLastAutoLoadCapped,
    setLastAutoLoad,
    relatedEpisodes,
    noteRelatedEpisodes,
    setLensWidenedNote,
    markExplicitLensChoice,
    takeExplicitLensChoice,
    cyclePreferredLayout,
  }
})
