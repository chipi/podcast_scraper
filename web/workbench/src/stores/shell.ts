import { defineStore } from 'pinia'
import { computed, ref, watch } from 'vue'
import { track } from '../lib/analytics'
import { fetchWithTimeout } from '../api/httpClient'
import { StaleGeneration } from '../utils/staleGeneration'
import { contentTypeInfo, isExtensionType, parseContentTypeInfo } from '../utils/contentTypes'

const CORPUS_PATH_STORAGE_KEY = 'ps_corpus_path'

function readRuntimeInjectedCorpusPath(): string {
  if (typeof window === 'undefined') {
    return ''
  }
  const w = window as Window & { __PODCAST_DEFAULT_CORPUS_PATH__?: string }
  const raw = w.__PODCAST_DEFAULT_CORPUS_PATH__
  return typeof raw === 'string' && raw.trim().length > 0 ? raw.trim() : ''
}

function readInitialCorpusPath(): string {
  try {
    if (typeof localStorage !== 'undefined') {
      const stored = localStorage.getItem(CORPUS_PATH_STORAGE_KEY)
      if (stored != null) {
        return stored
      }
    }
  } catch {
    /* ignore quota / private mode */
  }
  const viteDefault =
    (import.meta.env.VITE_DEFAULT_CORPUS_PATH as string | undefined) ?? ''
  if (viteDefault.trim().length > 0) {
    return viteDefault.trim()
  }
  return readRuntimeInjectedCorpusPath()
}

/**
 * Left query column surface. Single-value since Search v3 §S1 (Explore merge) —
 * the old ``'search' | 'explore'`` slide-mode is retired; LeftPanel always renders
 * the Search compact-launcher (per UXS-005 §Compact launcher (RFC-107)). The type
 * stays a discriminated union so future modes can be added without renaming call sites.
 */
export type LeftPanelSurface = 'search'

export const useShellStore = defineStore('shell', () => {
  const corpusPath = ref(readInitialCorpusPath())

  /** Left query column surface. Always ``'search'`` since Search v3 §S1 (Explore merged). */
  const leftPanelSurface = ref<LeftPanelSurface>('search')

  function setLeftPanelSurface(surface: LeftPanelSurface): void {
    if (leftPanelSurface.value !== surface) {
      track('left_panel_surface_switched', { surface })
    }
    leftPanelSurface.value = surface
  }

  /**
   * Debounce for the corpus-path → health re-probe. 300ms is short enough to
   * feel instant on paste and long enough to skip mid-typing intermediate
   * paths. Cleared when the path changes again before it fires.
   */
  let healthReprobeTimer: ReturnType<typeof setTimeout> | null = null

  watch(corpusPath, (v, oldV) => {
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(CORPUS_PATH_STORAGE_KEY, v)
      }
    } catch {
      /* ignore */
    }
    if (v.trim()) {
      track('corpus_path_changed')
    }
    // Bug fix (Search v3 followup): the initial ``fetchHealth`` in App.vue's
    // ``onMounted`` runs once. Without this watcher, changing the corpus
    // path in the status bar leaves ``healthStatus`` stale — SearchPanel
    // keeps ``#search-q`` + the Search button disabled with "Requires the
    // API." until a full reload. Re-probe the API here, debounced so the
    // status-bar textbox's per-keystroke input events don't spam the api.
    if (v.trim() === (oldV ?? '').trim()) {
      return
    }
    if (healthReprobeTimer !== null) {
      clearTimeout(healthReprobeTimer)
    }
    healthReprobeTimer = setTimeout(() => {
      healthReprobeTimer = null
      void fetchHealth()
    }, 300)
  })
  /**
   * The last `/api/health` body, as served (null when unreachable). Lets a build read flags this
   * viewer does not model.
   */
  const lastHealth = ref<Record<string, unknown> | null>(null)
  const healthStatus = ref<string | null>(null)
  const healthError = ref<string | null>(null)
  /** From GET /api/health when corpus/code versions may be mismatched (#796). */
  const corpusVersionWarning = ref<string | null>(null)
  /**
   * Whether the server can actually mint and verify sessions (#2118-era health change).
   *
   * `status` goes to "degraded" for this, but so does everything else, so a broken signing secret
   * looked identical to a corpus API being unavailable: a yellow badge with no cause. The two need
   * very different responses — one is "set the corpus path", the other is "every user is about to
   * be signed out". `null` = the server did not report it (older build).
   */
  const authReady = ref<boolean | null>(null)
  /** The server's session-secret identity. A CHANGE here means every existing session just died. */
  const authEpoch = ref<string | null>(null)
  /**
   * Bumped when the corpus CONTENT changed under this session — today, a pipeline job finishing.
   * Library and Digest are kept alive and otherwise reload only on a path or health change, so a
   * job run from the Dashboard left them showing the corpus as it was before it (2026-10-09).
   */
  const corpusRevision = ref(0)
  function noteCorpusChanged(): void {
    corpusRevision.value += 1
  }
  /** True only when /api/health reports corpus_library_api (avoids 404 on /api/corpus/* catalog). */
  const corpusLibraryApiAvailable = ref(false)
  /**
   * True when digest is usable: explicit `corpus_digest_api`, or omitted while catalog is
   * available (health JSON from builds before the flag existed — infer digest from library).
   */
  const corpusDigestApiAvailable = ref(false)
  /**
   * Covers / artwork + core HTTP routes: assume **on** until health says otherwise.
   * (Initial `false` made every row “No” if UI rendered before flags were applied, or after HMR.)
   */
  const corpusBinaryApiAvailable = ref(true)
  const artifactsApiAvailable = ref(true)
  const searchApiAvailable = ref(true)
  // Explore surface merged into Search v3 §S1 (RFC-107 §5). The server may still
  // advertise ``explore_api`` in /api/health, but no client consumer tracks it
  // anymore — the field is silently ignored in the health handler below.
  const indexRoutesApiAvailable = ref(true)
  const corpusMetricsApiAvailable = ref(true)
  /** True when /api/health reports CIL query routes. */
  const cilQueriesApiAvailable = ref(true)
  /** True when /api/health reports GET /api/corpus/persons/top (dashboard top voices). */
  const corpusPersonsApiAvailable = ref(true)
  /**
   * The artifact kinds the server serves (``artifact_kinds`` from health), or ``null`` when an older
   * server does not say. A downstream build reads it for its own kinds (GI).
   */
  const artifactKinds = ref<string[] | null>(null)
  /**
   * Content types the served corpus holds (``content_types`` from health): ``podcast_episode``,
   * plus ``news_article`` when it holds a shown news item (UXS-019's Type chip shows only then).
   */
  const contentTypes = ref<string[]>(['podcast_episode'])
  const hasNews = computed(() => contentTypes.value.includes('news_article'))
  /** The extensions' types the corpus holds; empty on a corpus of podcasts and news. */
  const extensionTypes = computed(() =>
    contentTypeInfo.value.filter((t) => isExtensionType(t.name)),
  )
  /** The Library's source, its top row (UXS-019): Podcasts (Shows, Episodes) or News (Publishers,
   *  Articles). The Digest's news band, an article and a news search row set News. */
  /** ``podcasts``, ``news``, or the name of an extension's catalogued type. */
  const libraryMode = ref<string>('podcasts')
  /** The News source's view: the publishers grid, or the article list (newest first). */
  const libraryNewsView = ref<'publishers' | 'articles'>('articles')
  /** The Library's News mode publisher filter (UXS-019's publisher page); '' = all. Set it with
   *  ``libraryMode = 'news'`` to open a publisher's page from elsewhere. */
  const libraryNewsPublisherId = ref('')
  /**
   * A main-tab switch asked for by a component that cannot emit to App (a rail section): App
   * applies it and clears it. One of the tabs App's ``switch-main-tab`` takes.
   */
  const pendingMainTab = ref<'digest' | 'library' | 'search' | 'graph' | 'dashboard' | null>(null)
  function requestMainTab(tab: 'digest' | 'library' | 'search' | 'graph' | 'dashboard'): void {
    pendingMainTab.value = tab
  }
  /** Open the Library in News mode, on one publisher's page when ``publisherId`` is given. */
  function openLibraryNews(publisherId = ''): void {
    libraryMode.value = 'news'
    libraryNewsView.value = 'articles'
    libraryNewsPublisherId.value = publisherId
    requestMainTab('library')
  }
  /** True only when GET/PUT /api/feeds is advertised (strict). */
  const feedsApiAvailable = ref(false)
  /** True only when GET/PUT /api/operator-config is advertised (strict). */
  const operatorConfigApiAvailable = ref(false)
  /** True only when POST/GET /api/jobs is advertised (strict). */
  const jobsApiAvailable = ref(false)
  const artifactsLoading = ref(false)
  const artifactsError = ref<string | null>(null)
  const artifactCount = ref<number | null>(null)
  const artifactList = ref<
    {
      name: string
      relative_path: string
      kind: string
      size_bytes: number
      mtime_utc: string
      publish_date: string
      content_type?: string
    }[]
  >([])
  /** Server-resolved absolute corpus path (returned by /api/artifacts). */
  const resolvedCorpusPath = ref<string | null>(null)
  /** Server hints (e.g. multi-feed corpus root for unified search index). */
  const corpusHints = ref<string[]>([])

  const hasCorpusPath = computed(() => corpusPath.value.trim().length > 0)

  const healthFetchGate = new StaleGeneration()
  const artifactListFetchGate = new StaleGeneration()

  /** API may send lowercase `ok`; show **OK** in the shell UI. */
  const healthStatusDisplay = computed(() => {
    const raw = healthStatus.value
    if (raw == null || !String(raw).trim()) {
      return ''
    }
    const s = String(raw).trim()
    return s.toLowerCase() === 'ok' ? 'OK' : s
  })

  /**
   * A degraded server whose CAUSE is authentication — the case worth naming.
   *
   * Everything else that degrades the server is recoverable by the operator on the spot (set a
   * corpus path, wait for an index). This one is not: sessions cannot be minted or verified, so
   * every user is signed out or about to be, and no amount of clicking in the viewer fixes it.
   * Reported separately so it does not hide inside a generic yellow badge.
   */
  const authDegraded = computed(() => authReady.value === false)

  function healthAdvertisesRoute(value: unknown): boolean {
    return value !== false
  }

  async function fetchHealth(): Promise<void> {
    const seq = healthFetchGate.bump()
    healthError.value = null
    try {
      const trimmedPath = corpusPath.value.trim()
      const healthUrl =
        trimmedPath.length > 0
          ? `/api/health?${new URLSearchParams({ path: trimmedPath }).toString()}`
          : '/api/health'
      const res = await fetchWithTimeout(healthUrl)
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`)
      }
      const body = (await res.json()) as {
        status?: string
        corpus_library_api?: boolean
        corpus_digest_api?: boolean
        corpus_binary_api?: boolean
        artifacts_api?: boolean
        search_api?: boolean
        explore_api?: boolean
        index_routes_api?: boolean
        corpus_metrics_api?: boolean
        cil_queries_api?: boolean
        corpus_persons_api?: boolean
        artifact_kinds?: string[] | null
        content_types?: string[] | null
        content_type_info?: unknown
        feeds_api?: boolean
        operator_config_api?: boolean
        jobs_api?: boolean
        corpus_version_warning?: string | null
        auth_ready?: boolean
        auth_epoch?: string | null
      }
      if (healthFetchGate.isStale(seq)) {
        return
      }
      lastHealth.value = body as Record<string, unknown>
      // Read BEFORE the status collapse below, which flattens every non-ok cause into one word.
      authReady.value = typeof body.auth_ready === 'boolean' ? body.auth_ready : null
      authEpoch.value = typeof body.auth_epoch === 'string' ? body.auth_epoch : null
      const rawStatus = body.status ?? 'unknown'
      const st = typeof rawStatus === 'string' ? rawStatus.trim() : String(rawStatus)
      /** Canonicalize so refetch / server casing does not spuriously notify watchers. */
      healthStatus.value = st.toLowerCase() === 'ok' ? 'ok' : st || 'unknown'
      corpusLibraryApiAvailable.value = body.corpus_library_api === true
      const digestFlag = body.corpus_digest_api
      if (digestFlag === false) {
        corpusDigestApiAvailable.value = false
      } else if (digestFlag === true) {
        corpusDigestApiAvailable.value = true
      } else {
        corpusDigestApiAvailable.value = corpusLibraryApiAvailable.value
      }
      corpusBinaryApiAvailable.value = healthAdvertisesRoute(body.corpus_binary_api)
      artifactsApiAvailable.value = healthAdvertisesRoute(body.artifacts_api)
      searchApiAvailable.value = healthAdvertisesRoute(body.search_api)
      // body.explore_api intentionally ignored — Explore surface merged into
      // Search v3 §S1; no client consumer.
      indexRoutesApiAvailable.value = healthAdvertisesRoute(body.index_routes_api)
      corpusMetricsApiAvailable.value = healthAdvertisesRoute(body.corpus_metrics_api)
      cilQueriesApiAvailable.value = healthAdvertisesRoute(body.cil_queries_api)
      corpusPersonsApiAvailable.value = healthAdvertisesRoute(body.corpus_persons_api)
      contentTypes.value = Array.isArray(body.content_types)
        ? body.content_types.filter((k: unknown): k is string => typeof k === 'string')
        : ['podcast_episode']
      contentTypeInfo.value = parseContentTypeInfo(body.content_type_info)
      artifactKinds.value = Array.isArray(body.artifact_kinds)
        ? body.artifact_kinds.filter((k: unknown): k is string => typeof k === 'string')
        : null
      feedsApiAvailable.value = body.feeds_api === true
      operatorConfigApiAvailable.value = body.operator_config_api === true
      jobsApiAvailable.value = body.jobs_api === true
      const warn = body.corpus_version_warning
      corpusVersionWarning.value =
        typeof warn === 'string' && warn.trim().length > 0 ? warn.trim() : null
    } catch (e) {
      if (healthFetchGate.isStale(seq)) {
        return
      }
      healthStatus.value = null
      lastHealth.value = null
      corpusLibraryApiAvailable.value = false
      corpusDigestApiAvailable.value = false
      corpusBinaryApiAvailable.value = false
      artifactsApiAvailable.value = false
      searchApiAvailable.value = false
      // exploreApiAvailable dropped — Search v3 §S1.
      indexRoutesApiAvailable.value = false
      corpusMetricsApiAvailable.value = false
      cilQueriesApiAvailable.value = false
      corpusPersonsApiAvailable.value = false
      // Unknown, not an empty list.
      artifactKinds.value = null
      contentTypes.value = ['podcast_episode']
      feedsApiAvailable.value = false
      operatorConfigApiAvailable.value = false
      jobsApiAvailable.value = false
      corpusVersionWarning.value = null
      // Back to UNKNOWN, not to the last thing a live server said. Every other flag is reset here
      // and these two were not, so a server that went away entirely kept reporting whatever its
      // final healthy poll claimed — `authDegraded` reading false while the server is gone, which
      // is the exact inverse of the signal (adversarial review 2026-09-18, on my own fix).
      authReady.value = null
      authEpoch.value = null
      healthError.value = e instanceof Error ? e.message : String(e)
    }
  }

  async function fetchArtifactList(): Promise<void> {
    const seq = artifactListFetchGate.bump()
    artifactsError.value = null
    artifactCount.value = null
    artifactList.value = []
    resolvedCorpusPath.value = null
    corpusHints.value = []
    if (!hasCorpusPath.value) {
      artifactsError.value = 'Set a corpus directory path (local output folder).'
      artifactsLoading.value = false
      return
    }
    artifactsLoading.value = true
    try {
      const q = new URLSearchParams({ path: corpusPath.value.trim() })
      const res = await fetchWithTimeout(`/api/artifacts?${q.toString()}`)
      if (!res.ok) {
        const detail = await res.text()
        throw new Error(detail || `HTTP ${res.status}`)
      }
      const body = (await res.json()) as {
        path?: string
        hints?: string[]
        artifacts?: {
          name: string
          relative_path: string
          kind: string
          size_bytes: number
          mtime_utc: string
          publish_date: string
          content_type?: string
        }[]
      }
      if (artifactListFetchGate.isStale(seq)) {
        return
      }
      const list = Array.isArray(body.artifacts) ? body.artifacts : []
      artifactList.value = list
      artifactCount.value = list.length
      if (typeof body.path === 'string' && body.path.trim()) {
        resolvedCorpusPath.value = body.path.trim()
      }
      corpusHints.value = Array.isArray(body.hints) ? body.hints.filter((h) => h.trim()) : []
    } catch (e) {
      if (artifactListFetchGate.isStale(seq)) {
        return
      }
      artifactsError.value = e instanceof Error ? e.message : String(e)
    } finally {
      if (artifactListFetchGate.isCurrent(seq)) {
        artifactsLoading.value = false
      }
    }
  }

  return {
    lastHealth,
    corpusRevision,
    noteCorpusChanged,
    corpusPath,
    leftPanelSurface,
    setLeftPanelSurface,
    healthStatus,
    healthStatusDisplay,
    authReady,
    authEpoch,
    authDegraded,
    healthError,
    corpusVersionWarning,
    corpusLibraryApiAvailable,
    corpusDigestApiAvailable,
    corpusBinaryApiAvailable,
    artifactsApiAvailable,
    searchApiAvailable,
    indexRoutesApiAvailable,
    corpusMetricsApiAvailable,
    cilQueriesApiAvailable,
    corpusPersonsApiAvailable,
    artifactKinds,
    contentTypes,
    hasNews,
    extensionTypes,
    libraryMode,
    libraryNewsView,
    libraryNewsPublisherId,
    pendingMainTab,
    requestMainTab,
    openLibraryNews,
    feedsApiAvailable,
    operatorConfigApiAvailable,
    jobsApiAvailable,
    artifactsLoading,
    artifactsError,
    artifactCount,
    artifactList,
    resolvedCorpusPath,
    corpusHints,
    hasCorpusPath,
    fetchHealth,
    fetchArtifactList,
  }
})
