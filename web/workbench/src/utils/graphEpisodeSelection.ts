/**
 * Graph initial load: filter artifact list rows by graph time lens, score episodes, then cap.
 */
import { episodeScoreBonuses } from '../extensions'
import { isItemNode, itemPublishedAt } from './itemNode'
import { formatUtcYmd } from './localCalendarDate'
import type { ParsedArtifact } from '../types/artifact'

/**
 * Tunable: max episodes merged on corpus graph auto-load (ceiling on episodes, not nodes).
 *
 * History: the old `cose` layout was ~O(n²) — 100 ep ≈ 2861 nodes ≈ 134s frozen canvas — so
 * the cap existed to bound layout time (15 cose-safe → 25 interim). #967 swapped to `fcose`
 * (spectral seed): the same ~2.9k nodes lay out in <1s, so layout is no longer the limit.
 *
 * The remaining cost at scale is canvas *interaction* (pan/zoom repaint + hit-testing), already
 * softened by degree-visibility + label-tier culling. A live devtools trace measured pan/zoom
 * FPS vs node count on a 14-core / DPR-1 laptop: ~1.5k nodes ≈ 37 fps (good), ~2.1k ≈ 25 fps
 * (sluggish), ~2.9k ≈ 20 fps (laggy) — degrading ~linearly, and worse on retina / low-end devices.
 *
 * That DPR-1 trace called 50 ep (≈ 1.4k nodes at prod density) the smooth ceiling, but on a
 * retina / DPR-2 display the same node count repaints ~4× the pixels and the first paint felt
 * stuck. The default is therefore tuned for the worst common case (retina laptop): ~22 ep
 * (≈ 600–700 nodes) keeps first paint + pan/zoom responsive there. The cap applies to every lens:
 * widening the time lens does not load more, it picks the newest `cap` episodes of the wider window,
 * so with `cap` or more episodes in the last 30 days, 90 days and All load the same ones (S7,
 * 2026-12-13). More episodes come only from an explicit choice: the status bar's file list (a manual
 * selection), an expand, or a build's hooks (Studio's cluster siblings add up to 10 after a load, so
 * the status line can read "32 episodes (capped)"). Do NOT raise this toward the full corpus
 * (100+ ep) without interaction mitigations first (LOD-during-gesture, edge culling) — #967.
 */
export const GRAPH_DEFAULT_EPISODE_CAP = 22

/** Tunable: recency component for the oldest episode in a dated lens window (linear floor). */
export const GRAPH_SCORE_RECENCY_MIN = 0.2
/** Tunable: recency component for the newest episode in the active decay window. */
export const GRAPH_SCORE_RECENCY_MAX = 1.0

/** Sum of the registered score bonuses for an episode stem (extension point `episodeScoreBonuses`). */
function registeredScoreBonus(stem: string): number {
  let total = 0
  for (const b of episodeScoreBonuses.list()) total += b.bonus(stem)
  return total
}
/**
 * Tunable: for **all time** graph lens, recency decays linearly over this many calendar days
 * ending at the newest corpus publish date; older episodes receive {@link GRAPH_SCORE_RECENCY_MIN}.
 */
export const GRAPH_SCORE_ALL_TIME_DECAY_DAYS = 90
/**
 * Tunable (future): max weight for GI Insight density once `/api/corpus/coverage` exposes per-episode counts.
 * Not applied until then; documented in UXS-001.
 */
export const GRAPH_SCORE_GI_DENSITY_MAX = 0.4

export type ArtifactListRowForGraph = {
  relative_path: string
  kind: string
  publish_date: string
  /** Omitted for a podcast episode. */
  content_type?: string
}

const YMD_RE = /^\d{4}-\d{2}-\d{2}$/

const MS_PER_DAY = 86400000

export function isValidPublishYmd(s: string): boolean {
  return YMD_RE.test(s.trim())
}

/** Corpus-relative stem shared by sibling ``*.gi.json`` / ``*.kg.json`` / ``*.bridge.json``. */
export function episodeStemFromArtifactRelPath(rel: string): string {
  const n = rel.replace(/\\/g, '/').trim()
  if (n.endsWith('.gi.json')) return n.slice(0, -'.gi.json'.length)
  if (n.endsWith('.kg.json')) return n.slice(0, -'.kg.json'.length)
  if (n.endsWith('.bridge.json')) return n.slice(0, -'.bridge.json'.length)
  return n
}

function sortKeyForYmd(ymd: string): string {
  return isValidPublishYmd(ymd) ? ymd : '0000-00-00'
}

function publishDayMs(ymd: string): number {
  const t = ymd.trim().slice(0, 10)
  if (!YMD_RE.test(t)) {
    return NaN
  }
  return Date.parse(`${t}T12:00:00`)
}

function recencyWeightLinear(
  publishMs: number,
  poolMinMs: number,
  poolMaxMs: number,
  lensMode: 'dated' | 'all_time',
): number {
  if (!Number.isFinite(publishMs)) {
    return GRAPH_SCORE_RECENCY_MIN
  }
  if (!Number.isFinite(poolMinMs) || !Number.isFinite(poolMaxMs)) {
    return GRAPH_SCORE_RECENCY_MAX
  }
  const lo = GRAPH_SCORE_RECENCY_MIN
  const hi = GRAPH_SCORE_RECENCY_MAX
  const spanBase = poolMaxMs - poolMinMs

  if (lensMode === 'dated') {
    if (spanBase <= 0) {
      return hi
    }
    const clamped = Math.min(Math.max(publishMs, poolMinMs), poolMaxMs)
    const t = (clamped - poolMinMs) / spanBase
    return lo + (hi - lo) * t
  }

  // All time: decay over GRAPH_SCORE_ALL_TIME_DECAY_DAYS ending at poolMaxMs
  const cutoff = poolMaxMs - GRAPH_SCORE_ALL_TIME_DECAY_DAYS * MS_PER_DAY
  if (publishMs <= cutoff) {
    return lo
  }
  const span = poolMaxMs - cutoff
  if (span <= 0) {
    return hi
  }
  const t = (publishMs - cutoff) / span
  return lo + (hi - lo) * t
}

type StemBlock = { publishYmd: string; paths: Set<string>; publishMs: number; type: string }

/**
 * The first ``cap`` of ``sorted`` taken in turns by content type, each type's own order kept: each
 * type gets its share of the cap, so a large type cannot push another out. With one type this is
 * ``sorted.slice(0, cap)``. The cap stays one total, since it bounds what the canvas draws.
 */
function takeByType<T>(sorted: T[], typeOf: (item: T) => string, cap: number): T[] {
  const queues = new Map<string, T[]>()
  for (const item of sorted) {
    const type = typeOf(item)
    const queue = queues.get(type)
    if (queue) queue.push(item)
    else queues.set(type, [item])
  }
  if (queues.size <= 1) return sorted.slice(0, cap)
  const chosen = new Set<T>()
  for (let turn = 0; chosen.size < Math.min(cap, sorted.length); turn += 1) {
    for (const queue of queues.values()) {
      const item = queue[turn]
      if (item !== undefined && chosen.size < cap) chosen.add(item)
    }
  }
  return sorted.filter((item) => chosen.has(item))
}

/**
 * ``sinceYmd`` empty = all time (score entire corpus; recency uses a trailing ``GRAPH_SCORE_ALL_TIME_DECAY_DAYS``
 * window from the newest publish date). Non-empty = publish_date >= since (local YYYY-MM-DD).
 * Returns relative paths for GI, KG, and bridge rows belonging to selected episode stems.
 *
 * Selection: ``score = recency_weight`` (see UXS-001 tunables). Tie-break: newer publish,
 * then stem id ascending.
 */
export function selectRelPathsForGraphLoad(
  artifactRows: ArtifactListRowForGraph[],
  sinceYmd: string,
  cap: number,
): { selectedRelPaths: string[]; wasCapped: boolean; episodeCount: number } {
  const capN = Math.max(1, cap)
  const since = sinceYmd.trim()
  const datedWindow = since.length > 0
  const lensMode: 'dated' | 'all_time' = datedWindow ? 'dated' : 'all_time'

  const byStem = new Map<string, StemBlock>()

  for (const row of artifactRows) {
    const k = row.kind
    if (k !== 'gi' && k !== 'kg' && k !== 'bridge') continue
    const rel = row.relative_path.replace(/\\/g, '/').trim()
    if (!rel) continue
    const stem = episodeStemFromArtifactRelPath(rel)
    if (!stem) continue
    const rawPd = String(row.publish_date || '').trim()
    const pd = isValidPublishYmd(rawPd) ? rawPd.slice(0, 10) : ''
    const block = byStem.get(stem) ?? {
      publishYmd: '',
      paths: new Set<string>(),
      publishMs: NaN,
      type: row.content_type ?? '',
    }
    if (pd && (!block.publishYmd || pd > block.publishYmd)) {
      block.publishYmd = pd
      block.publishMs = publishDayMs(pd)
    }
    block.paths.add(rel)
    byStem.set(stem, block)
  }

  let stems = Array.from(byStem.entries())

  if (datedWindow) {
    stems = stems.filter(([, v]) => {
      if (!isValidPublishYmd(v.publishYmd)) return false
      return v.publishYmd >= since
    })
  }

  if (stems.length === 0) {
    return { selectedRelPaths: [], wasCapped: false, episodeCount: 0 }
  }

  const finiteMs = stems
    .map(([, v]) => v.publishMs)
    .filter((ms) => Number.isFinite(ms)) as number[]
  const poolMinMs = finiteMs.length ? Math.min(...finiteMs) : NaN
  const poolMaxMs = finiteMs.length ? Math.max(...finiteMs) : NaN

  type Scored = { stem: string; block: StemBlock; score: number }
  const scored: Scored[] = stems.map(([stem, block]) => {
    const rec = recencyWeightLinear(block.publishMs, poolMinMs, poolMaxMs, lensMode)
    return { stem, block, score: rec + registeredScoreBonus(stem) }
  })

  scored.sort((a, b) => {
    if (b.score !== a.score) {
      return b.score - a.score
    }
    const ka = sortKeyForYmd(a.block.publishYmd)
    const kb = sortKeyForYmd(b.block.publishYmd)
    if (ka !== kb) {
      return kb.localeCompare(ka)
    }
    return a.stem.localeCompare(b.stem)
  })

  const inWindow = scored.length
  const chosen = takeByType(scored, (s) => s.block.type, capN)
  const wasCapped = inWindow > capN

  const selected = new Set<string>()
  for (const { block } of chosen) {
    for (const p of block.paths) selected.add(p)
  }

  return {
    selectedRelPaths: [...selected].sort((a, b) => a.localeCompare(b)),
    wasCapped,
    episodeCount: chosen.length,
  }
}

/**
 * The corpus graph's auto-load over a widening schedule (the requested window first, then wider):
 * the first window with episodes, or the last one, empty. `widened` says the window used is not the
 * requested one, so an explicit lens choice can say what it shows instead (S7, 2026-12-13).
 */
export function selectWithLensWidening<T extends { sinceYmd: string; label: string }>(
  artifactRows: ArtifactListRowForGraph[],
  schedule: readonly T[],
  cap: number,
): { selectedRelPaths: string[]; wasCapped: boolean; episodeCount: number; applied: T; widened: boolean } {
  let result = { selectedRelPaths: [] as string[], wasCapped: false, episodeCount: 0 }
  let applied = schedule[0]!
  for (const step of schedule) {
    result = selectRelPathsForGraphLoad(artifactRows, step.sinceYmd, cap)
    applied = step
    if (result.selectedRelPaths.length > 0) break
  }
  return { ...result, applied, widened: applied !== schedule[0] }
}

function publishMsFromEpisodeNode(art: ParsedArtifact): number | null {
  const nodes = Array.isArray(art.data.nodes) ? art.data.nodes : []
  for (const n of nodes) {
    if (!n || !isItemNode(n)) continue
    const raw = itemPublishedAt(n.properties)
    if (raw == null) continue
    const ms = Date.parse(String(raw).trim())
    if (Number.isFinite(ms)) return ms
  }
  return null
}

/** Calendar day for a parsed GI/KG artifact (local) with ingested fallback from file mtime. */
export function calendarPublishYmdFromParsedArtifact(
  art: ParsedArtifact,
  fileLastModifiedMs: number,
): string {
  const ms = publishMsFromEpisodeNode(art)
  if (ms != null) {
    return formatUtcYmd(new Date(ms))
  }
  return formatUtcYmd(new Date(fileLastModifiedMs))
}

export type LocalArtifactCandidate = {
  art: ParsedArtifact
  relKey: string
  publishYmd: string
  fileLastModifiedMs: number
}

type LocalStemBlock = { publishYmd: string; arts: ParsedArtifact[]; maxMtime: number; publishMs: number }

/**
 * After parsing local files, cap by graph lens (``sinceYmd`` empty = all) and ``cap`` episodes.
 * Uses the same scoring as {@link selectRelPathsForGraphLoad}.
 */
export function selectParsedArtifactsForGraphLoad(
  candidates: LocalArtifactCandidate[],
  sinceYmd: string,
  cap: number,
): { kept: ParsedArtifact[]; wasCapped: boolean; episodeCount: number } {
  const capN = Math.max(1, cap)
  const since = sinceYmd.trim()
  const datedWindow = since.length > 0
  const lensMode: 'dated' | 'all_time' = datedWindow ? 'dated' : 'all_time'

  const byStem = new Map<string, LocalStemBlock>()

  for (const c of candidates) {
    const name = c.art.name.replace(/\\/g, '/')
    const stem = episodeStemFromArtifactRelPath(name) || name
    const block = byStem.get(stem) ?? {
      publishYmd: '',
      arts: [],
      maxMtime: 0,
      publishMs: NaN,
    }
    block.arts.push(c.art)
    block.maxMtime = Math.max(block.maxMtime, c.fileLastModifiedMs)
    const ymd = c.publishYmd
    if (isValidPublishYmd(ymd) && (!block.publishYmd || ymd > block.publishYmd)) {
      block.publishYmd = ymd
      block.publishMs = publishDayMs(ymd)
    }
    byStem.set(stem, block)
  }

  for (const [, v] of byStem) {
    if (!v.publishYmd) {
      v.publishYmd = formatUtcYmd(new Date(v.maxMtime))
      v.publishMs = publishDayMs(v.publishYmd)
    }
  }

  let stems = Array.from(byStem.entries())
  if (datedWindow) {
    stems = stems.filter(([, v]) => isValidPublishYmd(v.publishYmd) && v.publishYmd >= since)
  }

  if (stems.length === 0) {
    return { kept: [], wasCapped: false, episodeCount: 0 }
  }

  const finiteMs = stems
    .map(([, v]) => v.publishMs)
    .filter((ms) => Number.isFinite(ms)) as number[]
  const poolMinMs = finiteMs.length ? Math.min(...finiteMs) : NaN
  const poolMaxMs = finiteMs.length ? Math.max(...finiteMs) : NaN

  type Scored = { stem: string; block: LocalStemBlock; score: number }
  const scored: Scored[] = stems.map(([stem, block]) => {
    const rec = recencyWeightLinear(block.publishMs, poolMinMs, poolMaxMs, lensMode)
    return { stem, block, score: rec + registeredScoreBonus(stem) }
  })

  scored.sort((a, b) => {
    if (b.score !== a.score) {
      return b.score - a.score
    }
    const ka = sortKeyForYmd(a.block.publishYmd)
    const kb = sortKeyForYmd(b.block.publishYmd)
    if (ka !== kb) {
      return kb.localeCompare(ka)
    }
    return a.stem.localeCompare(b.stem)
  })

  const inWindow = scored.length
  const chosen = scored.slice(0, capN)
  const wasCapped = inWindow > capN
  const kept: ParsedArtifact[] = []
  for (const { block } of chosen) {
    kept.push(...block.arts)
  }
  return { kept, wasCapped, episodeCount: chosen.length }
}
