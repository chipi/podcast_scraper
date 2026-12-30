<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { fetchCorpusCoverage, type CorpusCoverageResponse } from '../../api/corpusCoverageApi'
import { fetchCorpusDigest, type CorpusDigestResponse } from '../../api/digestApi'
import { fetchCorpusFeeds, type CorpusFeedItem } from '../../api/corpusLibraryApi'
import { fetchCorpusRunsSummary, type CorpusRunSummaryItem } from '../../api/corpusMetricsApi'
import { dashboardCards, type DashboardCard } from '../../extensions'
import { useDashboardNavStore } from '../../stores/dashboardNav'
import { useIndexStatsStore } from '../../stores/indexStats'
import { useShellStore } from '../../stores/shell'
import { lastYmdOfMonth } from '../../utils/dashboardTime'
import { localDay } from '../../utils/formatting'
import { StaleGeneration } from '../../utils/staleGeneration'
import ArtifactActivityChart from './ArtifactActivityChart.vue'
import DashboardNewsCounts from './DashboardNewsCounts.vue'
import BriefingCard from './BriefingCard.vue'
import CoverageByMonthChart from './CoverageByMonthChart.vue'
import TypeCoverageTable from './TypeCoverageTable.vue'
import FeedCoverageTable from './FeedCoverageTable.vue'
import IndexStatusCard from './IndexStatusCard.vue'
import CostRollupCard from './CostRollupCard.vue'
import IntelligenceSnapshot from './IntelligenceSnapshot.vue'
import TopicBriefingCards from './TopicBriefingCards.vue'
import QueryActivityChart from './QueryActivityChart.vue'
import PipelineAdExcisionMetrics from './PipelineAdExcisionMetrics.vue'
import PipelineCleanupMetrics from './PipelineCleanupMetrics.vue'
import PipelineFeedHistoryGrid from './PipelineFeedHistoryGrid.vue'
import PipelineJobHistoryStrip from './PipelineJobHistoryStrip.vue'
import PipelineJobLogDialog from './PipelineJobLogDialog.vue'
import PipelineJobsCard from './PipelineJobsCard.vue'
import PipelineRunHistoryStrip from './PipelineRunHistoryStrip.vue'
import PipelineStageChart from './PipelineStageChart.vue'
import VerticalBarChart from './VerticalBarChart.vue'

const emit = defineEmits<{
  'go-graph': [targetId?: string, focusFallbackId?: string, targetLabel?: string]
  'open-library': []
  'open-digest': []
}>()

const shell = useShellStore()
const indexStats = useIndexStatsStore()

/** The topic grid: this viewer's own cards plus any a build registered, in `order`. */
const topicCards = computed<DashboardCard[]>(() =>
  [
    { id: 'topic-briefing', region: 'topics' as const, order: 50, span: 2 as const, component: TopicBriefingCards,
      props: { digest: digestIntel.value } },
    ...dashboardCards.list().filter((c) => c.region === 'topics'),
  ].sort((a, b) => (a.order ?? 0) - (b.order ?? 0)),
)
/** The briefing renders nothing until a topic band has hits (TopicBriefingCards), so without a
 *  registered topic card the section would be a heading over nothing. */
const topicSectionShown = computed(
  () =>
    topicCards.value.some((c) => c.id !== 'topic-briefing') ||
    (digestIntel.value?.topics ?? []).some((b) => (b.hits?.length ?? 0) > 0),
)
const overviewCards = computed(() => dashboardCards.list().filter((c) => c.region === 'overview'))
const peopleCards = computed(() => dashboardCards.list().filter((c) => c.region === 'people'))
const coverageCards = computed(() => dashboardCards.list().filter((c) => c.region === 'coverage'))
const SPAN_CLASS = { 1: 'xl:col-span-1', 2: 'xl:col-span-2', 4: 'xl:col-span-4' } as const
const dashboardNav = useDashboardNavStore()

const dashTab = ref<'coverage' | 'intelligence' | 'pipeline'>('coverage')
/** Sub-tabs inside Pipeline: active jobs, finished job strip, corpus run strip. */
const pipelineActivityTab = ref<'jobs' | 'job_history' | 'history'>('jobs')
const runs = ref<CorpusRunSummaryItem[]>([])
const coverage = ref<CorpusCoverageResponse | null>(null)
const feeds = ref<CorpusFeedItem[]>([])
const digestIntel = ref<CorpusDigestResponse | null>(null)
const dashLoading = ref(false)
const dashError = ref<string | null>(null)
const dashGate = new StaleGeneration()
/** Overlapping digest-only fetches (Intelligence tab) vs full dashboard refresh. */
const digestIntelGate = new StaleGeneration()

function selectTab(tab: 'coverage' | 'intelligence' | 'pipeline'): void {
  dashTab.value = tab
}

function selectPipelineActivityTab(tab: 'jobs' | 'job_history' | 'history'): void {
  pipelineActivityTab.value = tab
}

/** From Briefing “Last run” Details — Pipeline tab + Job history (finished HTTP jobs). */
async function openPipelineJobHistory(): Promise<void> {
  dashTab.value = 'pipeline'
  pipelineActivityTab.value = 'job_history'
  await nextTick()
  document
    .querySelector<HTMLElement>('[data-testid="pipeline-jobs-history-panel"]')
    ?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
}

/** From Briefing action “View in Pipeline” — Pipeline tab + corpus Run history strip. */
async function openPipelineRunHistory(): Promise<void> {
  dashTab.value = 'pipeline'
  pipelineActivityTab.value = 'history'
  await nextTick()
  document
    .querySelector<HTMLElement>('[data-testid="pipeline-jobs-history-panel"]')
    ?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
}

/** Corpus snapshot (7d digest) for Intelligence — not tied to full dashboard load. */
async function refreshIntelligenceDigest(): Promise<void> {
  const seq = digestIntelGate.bump()
  const root = shell.corpusPath.trim()
  if (!root || !shell.healthStatus) {
    return
  }
  const d = await fetchCorpusDigest(root, {
    window: '7d',
    compact: false,
    maxRows: 3,
  }).catch(() => null)
  if (digestIntelGate.isStale(seq)) {
    return
  }
  digestIntel.value = d
}

async function refreshDashboard(): Promise<void> {
  const seq = dashGate.bump()
  digestIntelGate.invalidate()
  dashLoading.value = true
  dashError.value = null
  const root = shell.corpusPath.trim()
  if (!root || !shell.healthStatus) {
    runs.value = []
    coverage.value = null
    feeds.value = []
    digestIntel.value = null
    if (dashGate.isCurrent(seq)) {
      dashLoading.value = false
    }
    return
  }
  try {
    void indexStats.refreshIndexStats()
    // Artifact activity (§4.3) reads the shell's artifact list; only the Graph sync and the
    // status-bar List fetched it, so a Dashboard opened first showed a false 14-day alarm.
    void shell.fetchArtifactList()
    const sum = await fetchCorpusRunsSummary(root)
    if (dashGate.isStale(seq)) {
      return
    }
    runs.value = Array.isArray(sum.runs) ? sum.runs : []
    coverage.value = await fetchCorpusCoverage(root).catch(() => null)
    try {
      const fd = await fetchCorpusFeeds(root)
      if (dashGate.isStale(seq)) {
        return
      }
      feeds.value = fd.feeds ?? []
    } catch {
      feeds.value = []
    }
    digestIntel.value = await fetchCorpusDigest(root, {
      window: '7d',
      compact: false,
      maxRows: 3,
    }).catch(() => null)
    if (dashGate.isStale(seq)) {
      return
    }
  } catch (e) {
    if (dashGate.isStale(seq)) {
      return
    }
    dashError.value = e instanceof Error ? e.message : String(e)
    runs.value = []
    coverage.value = null
  } finally {
    if (dashGate.isCurrent(seq)) {
      dashLoading.value = false
    }
  }
}

watch(
  () => [shell.corpusPath, shell.healthStatus] as const,
  () => {
    void refreshDashboard()
  },
  { immediate: true },
)

watch(dashTab, (t) => {
  if (t === 'intelligence') {
    void refreshIntelligenceDigest()
  }
})

const latestRun = computed(() => runs.value[0] ?? null)

const stagesLatest = computed(() => {
  const r = latestRun.value
  if (!r) {
    return []
  }
  return [
    { label: 'Scraping', seconds: Math.max(0, r.time_scraping_seconds ?? 0) },
    { label: 'Parsing', seconds: Math.max(0, r.time_parsing_seconds ?? 0) },
    { label: 'Normalizing', seconds: Math.max(0, r.time_normalizing_seconds ?? 0) },
    { label: 'I/O & waiting', seconds: Math.max(0, r.time_io_and_waiting_seconds ?? 0) },
  ]
})

const durationFive = computed(() => {
  const dated = runs.value.filter(
    (r) => (r.created_at?.length ?? 0) >= 10 && r.run_duration_seconds != null,
  )
  const chrono = [...dated].sort((a, b) => (a.created_at ?? '').localeCompare(b.created_at ?? ''))
  const last5 = chrono.slice(-5)
  const avg = last5.length
    ? last5.reduce((a, r) => a + (r.run_duration_seconds ?? 0), 0) / last5.length
    : 0
  const lastDur = last5[last5.length - 1]?.run_duration_seconds ?? 0
  let title = 'Run duration stable — within 10% of 5-run average'
  if (last5.length >= 2 && avg > 0) {
    const delta = (lastDur - avg) / avg
    if (delta > 0.1) {
      title = `Latest run ${Math.round(delta * 100)}% slower than 5-run average`
    } else if (delta < -0.1) {
      title = `Latest run ${Math.round(-delta * 100)}% faster than 5-run average`
    }
  }
  return {
    title,
    labels: last5.map((r) => (localDay(r.created_at) ?? '')),
    values: last5.map((r) => r.run_duration_seconds ?? 0),
  }
})

const episodesPerRun = computed(() => {
  const dated = runs.value.filter((r) => (r.created_at?.length ?? 0) >= 10)
  const chrono = [...dated].sort((a, b) => (a.created_at ?? '').localeCompare(b.created_at ?? ''))
  const cap = chrono.slice(-48)
  const eps = cap.map((r) => r.episodes_scraped_total ?? 0)
  const avg = eps.length ? eps.reduce((a, b) => a + b, 0) / eps.length : 0
  const title =
    eps.length >= 3 && eps.slice(-3).every((v) => v < avg * 0.85)
      ? 'Processing volume declining — last 3 runs below average'
      : `Average ${avg.toFixed(0)} episodes per run`
  return {
    title,
    labels: cap.map((r) => (localDay(r.created_at) ?? '')),
    values: eps,
  }
})

const latestOutcomes = computed(() => latestRun.value?.episode_outcomes ?? {})

function onSelectMonth(ym: string): void {
  dashboardNav.setHandoff({
    kind: 'library',
    since: `${ym}-01`,
    until: lastYmdOfMonth(ym),
    missingKgOnly: true,
  })
  emit('open-library')
}

function onSelectFeed(fid: string): void {
  dashboardNav.setHandoff({ kind: 'library', feedId: fid })
  emit('open-library')
}

function openLibraryFailures(): void {
  dashboardNav.setHandoff({ kind: 'library' })
  emit('open-library')
}
</script>

<template>
  <div class="space-y-4 pb-8 text-surface-foreground">
    <p
      v-if="dashLoading"
      class="text-xs text-muted"
    >
      Loading dashboard…
    </p>
    <p
      v-if="dashError"
      class="text-xs text-danger"
    >
      {{ dashError }}
    </p>

    <BriefingCard
      :runs="runs"
      :coverage="coverage"
      :index-env="indexStats.indexEnvelope"
      :catalog-feed-count="feeds.length"
      :corpus-path="shell.corpusPath"
      :api-ready="Boolean(shell.healthStatus)"
      @select-tab="selectTab"
      @open-pipeline-job-history="void openPipelineJobHistory()"
      @open-pipeline-run-history="void openPipelineRunHistory()"
      @open-index-controls="indexStats.requestOpenIndexDialog()"
      @open-library="emit('open-library')"
    />
    <DashboardNewsCounts />

    <nav
      class="flex flex-wrap gap-1 rounded border border-border bg-elevated p-0.5 text-xs font-medium"
      role="tablist"
      aria-label="Dashboard tabs"
    >
      <button
        type="button"
        role="tab"
        :aria-selected="dashTab === 'coverage'"
        class="rounded px-3 py-1"
        :class="
          dashTab === 'coverage'
            ? 'bg-primary text-primary-foreground'
            : 'text-muted hover:bg-overlay'
        "
        data-testid="dashboard-tab-coverage"
        @click="selectTab('coverage')"
      >
        Coverage
      </button>
      <button
        type="button"
        role="tab"
        :aria-selected="dashTab === 'intelligence'"
        class="rounded px-3 py-1"
        :class="
          dashTab === 'intelligence'
            ? 'bg-primary text-primary-foreground'
            : 'text-muted hover:bg-overlay'
        "
        data-testid="dashboard-tab-intelligence"
        @click="selectTab('intelligence')"
      >
        Intelligence
      </button>
      <button
        type="button"
        role="tab"
        :aria-selected="dashTab === 'pipeline'"
        class="rounded px-3 py-1"
        :class="
          dashTab === 'pipeline'
            ? 'bg-primary text-primary-foreground'
            : 'text-muted hover:bg-overlay'
        "
        data-testid="dashboard-tab-pipeline"
        @click="selectTab('pipeline')"
      >
        Pipeline
      </button>
    </nav>

    <div
      v-if="dashTab === 'coverage'"
      class="space-y-4"
      role="tabpanel"
    >
      <TypeCoverageTable v-if="coverage?.by_type" :rows="coverage.by_type" />
      <CoverageByMonthChart
        v-if="coverage"
        :rows="coverage.by_month"
        @select-month="onSelectMonth"
      />
      <component
        :is="card.component"
        v-for="card in coverageCards"
        :key="card.id"
        v-bind="card.props ?? {}"
        :coverage="coverage"
        @go-graph="(id?: string, fb?: string, label?: string) => emit('go-graph', id, fb, label)"
        @open-library="emit('open-library')"
      />
      <FeedCoverageTable
        v-if="coverage"
        :rows="coverage.by_feed"
        :feeds-indexed="indexStats.indexEnvelope?.stats?.feeds_indexed ?? []"
        @select-feed="onSelectFeed"
      />
      <ArtifactActivityChart
        :artifact-items="shell.artifactList"
        :loaded="shell.artifactCount !== null"
      />
      <IndexStatusCard />
      <CostRollupCard />
    </div>

    <div
      v-else-if="dashTab === 'intelligence'"
      class="space-y-6"
      role="tabpanel"
    >
      <!-- Full-width summary row. -->
      <IntelligenceSnapshot
        :digest="digestIntel"
        @open-digest="emit('open-digest')"
      />

      <component
        :is="card.component"
        v-for="card in overviewCards"
        :key="card.id"
        v-bind="card.props ?? {}"
        @go-graph="(id?: string, fb?: string, label?: string) => emit('go-graph', id, fb, label)"
        @open-library="emit('open-library')"
      />

      <!-- Topic intelligence — the topic-related widgets grouped together (#1), laid out on a
           standard 4-col grid with per-widget spans (#2): wide/tall cards span 2 cols, compact
           cards 1. Each widget is a self-contained card; the grid cell sizes it. -->
      <section
        v-if="topicSectionShown"
        aria-labelledby="dash-intel-topics"
      >
        <h3
          id="dash-intel-topics"
          class="mb-2 text-[11px] font-semibold uppercase tracking-wide text-muted"
        >
          Topics
        </h3>
        <div class="grid grid-cols-1 items-start gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <div
            v-for="card in topicCards"
            :key="card.id"
            :class="SPAN_CLASS[card.span ?? 2]"
          >
            <component
              :is="card.component"
              v-bind="card.props ?? {}"
              @go-graph="(id?: string, fb?: string, label?: string) => emit('go-graph', id, fb, label)"
              @open-library="emit('open-library')"
            />
          </div>
        </div>
      </section>

      <!-- Pipeline & activity — quality/throughput widgets; the compact metric cards fit 1x1. -->
      <section aria-labelledby="dash-intel-pipeline">
        <h3
          id="dash-intel-pipeline"
          class="mb-2 text-[11px] font-semibold uppercase tracking-wide text-muted"
        >
          Pipeline &amp; activity
        </h3>
        <div class="grid grid-cols-1 items-start gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <!-- empty:hidden: the chart renders nothing without searches; drop its empty cell. -->
          <div class="empty:hidden xl:col-span-2"><QueryActivityChart /></div>
          <div class="xl:col-span-1"><PipelineCleanupMetrics :run="latestRun" /></div>
          <div class="xl:col-span-1"><PipelineAdExcisionMetrics :run="latestRun" /></div>
        </div>
      </section>

      <!-- People: only a build's cards (`dashboardCards`, region `people`). -->
      <section
        v-if="peopleCards.length"
        aria-labelledby="dash-intel-people"
      >
        <h3
          id="dash-intel-people"
          class="mb-2 text-[11px] font-semibold uppercase tracking-wide text-muted"
        >
          People
        </h3>
        <div class="grid grid-cols-1 items-start gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <div
            v-for="card in peopleCards"
            :key="card.id"
            :class="SPAN_CLASS[card.span ?? 2]"
          >
            <component
              :is="card.component"
              v-bind="card.props ?? {}"
              @go-graph="(id?: string, fb?: string, label?: string) => emit('go-graph', id, fb, label)"
              @open-library="emit('open-library')"
            />
          </div>
        </div>
      </section>
    </div>

    <div
      v-else
      class="space-y-4"
      role="tabpanel"
    >
      <div
        class="rounded border border-border bg-surface text-sm text-surface-foreground"
        data-testid="pipeline-jobs-history-panel"
      >
        <nav
          class="flex flex-wrap gap-1 border-b border-border bg-elevated/30 px-2 py-1.5"
          role="tablist"
          aria-label="Jobs, job history, and run history"
        >
          <button
            type="button"
            role="tab"
            :aria-selected="pipelineActivityTab === 'jobs'"
            class="rounded px-2.5 py-1 text-[10px] font-medium"
            :class="
              pipelineActivityTab === 'jobs'
                ? 'bg-primary text-primary-foreground'
                : 'text-muted hover:bg-overlay'
            "
            data-testid="dashboard-pipeline-subtab-jobs"
            @click="selectPipelineActivityTab('jobs')"
          >
            Jobs
          </button>
          <button
            type="button"
            role="tab"
            :aria-selected="pipelineActivityTab === 'job_history'"
            class="rounded px-2.5 py-1 text-[10px] font-medium"
            :class="
              pipelineActivityTab === 'job_history'
                ? 'bg-primary text-primary-foreground'
                : 'text-muted hover:bg-overlay'
            "
            data-testid="dashboard-pipeline-subtab-job-history"
            @click="selectPipelineActivityTab('job_history')"
          >
            Job history
          </button>
          <button
            type="button"
            role="tab"
            :aria-selected="pipelineActivityTab === 'history'"
            class="rounded px-2.5 py-1 text-[10px] font-medium"
            :class="
              pipelineActivityTab === 'history'
                ? 'bg-primary text-primary-foreground'
                : 'text-muted hover:bg-overlay'
            "
            data-testid="dashboard-pipeline-subtab-history"
            @click="selectPipelineActivityTab('history')"
          >
            Run history
          </button>
        </nav>
        <div class="p-3" role="tabpanel">
          <PipelineJobsCard
            v-if="pipelineActivityTab === 'jobs'"
            embedded
            active-jobs-only
            @go-to-job-history="selectPipelineActivityTab('job_history')"
          />
          <PipelineJobHistoryStrip
            v-else-if="pipelineActivityTab === 'job_history'"
            embedded
          />
          <PipelineRunHistoryStrip
            v-else
            embedded
            :runs="runs"
          />
        </div>
      </div>
      <div
        v-if="durationFive.labels.length"
        data-testid="pipeline-duration-trend"
      >
        <VerticalBarChart
          :title="durationFive.title"
          :labels="durationFive.labels"
          :values="durationFive.values"
          y-axis-label="Seconds"
          insight-text="Wall clock from metrics.run_duration_seconds (5 most recent runs)."
        />
      </div>
      <div class="grid gap-4 lg:grid-cols-2">
        <PipelineStageChart
          v-if="stagesLatest.some((s) => s.seconds > 0)"
          :stages="stagesLatest"
        />
        <div
          class="rounded border border-border bg-surface p-3 text-sm"
          data-testid="pipeline-episode-outcomes"
        >
          <h3 class="mb-2 text-[10px] font-semibold uppercase tracking-wider text-muted">
            Episode outcomes, latest run
          </h3>
          <p>
            <span class="text-success">●</span> {{ (latestOutcomes.ok ?? 0).toLocaleString() }} succeeded
          </p>
          <p>
            <span class="text-muted">○</span> {{ (latestOutcomes.skipped ?? 0).toLocaleString() }} skipped
          </p>
          <p>
            <span class="text-danger">✗</span> {{ (latestOutcomes.failed ?? 0).toLocaleString() }} failed
            <button
              v-if="(latestOutcomes.failed ?? 0) > 0"
              type="button"
              class="ml-2 text-xs font-medium text-primary hover:underline"
              @click="openLibraryFailures"
            >
              View failures →
            </button>
          </p>
        </div>
      </div>
      <div
        v-if="episodesPerRun.labels.length"
        data-testid="pipeline-episodes-per-run"
      >
        <VerticalBarChart
          :title="episodesPerRun.title"
          :labels="episodesPerRun.labels"
          :values="episodesPerRun.values"
          y-axis-label="Episodes"
          insight-text="Episodes scraped per run from run.json summaries."
        />
      </div>
      <PipelineFeedHistoryGrid
        :runs="runs"
        :feeds="feeds"
      />
    </div>

    <!-- Single in-app log viewer instance; opened from any pipeline surface (#695). -->
    <PipelineJobLogDialog />
  </div>
</template>
