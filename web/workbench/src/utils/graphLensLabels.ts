import { utcYmdDaysAgo } from './localCalendarDate'

/** Which graph lens control matches ``sinceYmd`` (Digest preset pattern). */
export function graphLensActivePreset(
  sinceYmd: string,
): 'all' | '7' | '30' | '90' | 'custom' {
  const s = sinceYmd.trim()
  if (!s) return 'all'
  if (s === utcYmdDaysAgo(7)) return '7'
  if (s === utcYmdDaysAgo(30)) return '30'
  if (s === utcYmdDaysAgo(90)) return '90'
  return 'custom'
}

/** Human-readable graph lens label for the status line. */
export function graphLensSummaryLabel(sinceYmd: string): string {
  const s = sinceYmd.trim()
  if (!s) {
    return 'all time'
  }
  if (s === utcYmdDaysAgo(7)) return 'last 7 days'
  if (s === utcYmdDaysAgo(30)) return 'last 30 days'
  if (s === utcYmdDaysAgo(90)) return 'last 90 days'
  return `since ${s}`
}

/**
 * The status line's note when an explicit lens choice had no episodes and the corpus sync widened
 * it (database's ruling, 2026-12-13), e.g. "No episodes in the last 7 days; showing the last 30 days".
 */
export function graphLensWidenedNote(requestedSinceYmd: string, appliedSinceYmd: string): string {
  const req = graphLensSummaryLabel(requestedSinceYmd)
  const got = graphLensSummaryLabel(appliedSinceYmd)
  const within = req.startsWith('last ') ? `in the ${req}` : req
  const showing = got.startsWith('last ') ? `the ${got}` : got
  return `No episodes ${within}; showing ${showing}`
}

/** The note for a corpus sync's outcome: only an explicit lens choice that widened and found episodes. */
export function graphLensSyncNote(o: {
  explicit: boolean
  widened: boolean
  found: boolean
  requestedSinceYmd: string
  appliedSinceYmd: string
}): string | null {
  return o.explicit && o.widened && o.found
    ? graphLensWidenedNote(o.requestedSinceYmd, o.appliedSinceYmd)
    : null
}

export function formatGraphNodeCount(n: number): string {
  if (!Number.isFinite(n) || n < 0) return '0'
  if (n >= 1000) {
    const k = n / 1000
    const t = k >= 10 ? k.toFixed(0) : k.toFixed(1).replace(/\.0$/, '')
    return `${t}k`
  }
  return String(Math.floor(n))
}
