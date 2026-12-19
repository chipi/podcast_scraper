/**
 * Transcript in-app viewer: size guard, highlight range, optional Whisper segments sidecar.
 *
 * Gate 0 (2026-04): sampled transcript `.txt` files under `.test_outputs` are ~10–50 KiB;
 * default cap leaves headroom for long podcasts without Range requests yet.
 */
export const DEFAULT_TRANSCRIPT_VIEWER_MAX_BYTES = 5 * 1024 * 1024

export type TranscriptSegment = {
  startSec: number
  endSec: number
  text: string
  /** The segment's voice label (``speaker_label``), when the sidecar carries one. */
  speakerLabel?: string | null
  /** The label the stored body's turn prefix carries (``label_in_text``), when not ``speakerLabel``. */
  labelInText?: string | null
}

function toFiniteNumber(v: unknown): number | null {
  if (typeof v === 'number' && Number.isFinite(v)) {
    return v
  }
  if (typeof v === 'string' && v.trim()) {
    const n = Number(v)
    return Number.isFinite(n) ? n : null
  }
  return null
}

/**
 * Path to `{base}.segments.json` next to the transcript file (pipeline convention).
 * Handles `.cleaned.txt` → `.cleaned.segments.json` and `.adfree.txt` →
 * `.adfree.segments.json` (#974 ad-free processing base) — strips the last extension.
 */
export function segmentsSidecarRelpathFromTranscriptRelpath(transcriptRelpath: string): string {
  const t = transcriptRelpath
    .trim()
    .replace(/\\/g, '/')
    .replace(/^\/+/, '')
    .replace(/\/+/g, '/')
  if (!t) {
    return '.segments.json'
  }
  const lastDot = t.lastIndexOf('.')
  if (lastDot <= 0) {
    return `${t}.segments.json`
  }
  const base = t.slice(0, lastDot)
  return `${base}.segments.json`
}

/**
 * Parse Whisper-style segment list (seconds). Returns null if not a non-empty array.
 */
export function parseTranscriptSegmentsJson(raw: unknown): TranscriptSegment[] | null {
  if (!Array.isArray(raw) || raw.length === 0) {
    return null
  }
  const out: TranscriptSegment[] = []
  for (const row of raw) {
    if (row == null || typeof row !== 'object') {
      continue
    }
    const o = row as Record<string, unknown>
    const start = toFiniteNumber(o.start ?? o.start_time)
    const end = toFiniteNumber(o.end ?? o.end_time)
    const text = typeof o.text === 'string' ? o.text : ''
    if (start == null && end == null) {
      continue
    }
    const seg: TranscriptSegment = {
      startSec: start ?? end ?? 0,
      endSec: end ?? start ?? 0,
      text,
    }
    if (typeof o.speaker_label === 'string' && o.speaker_label.trim()) {
      seg.speakerLabel = o.speaker_label.trim()
    }
    if (typeof o.label_in_text === 'string' && o.label_in_text.trim()) {
      seg.labelInText = o.label_in_text.trim()
    }
    out.push(seg)
  }
  return out.length > 0 ? out : null
}

/**
 * An edit the viewer makes to the stored body at render: ``text`` goes in at ``at``, in place of the
 * ``replace`` characters there (a turn line the text lacks: none; a prefix spelled as the speaker
 * is shown: its label). ``at`` indexes the stored body, which highlights are measured on.
 */
export type TurnBreak = { at: number; text: string; replace?: number }

const TURN_PREFIX_ONLY = /^\s*[^:\n]{1,80}:\s*$/

/**
 * Turn lines the text lacks (database, 2026-12-12): where two voices once carried one name, the
 * stored text holds both in one turn line, and a later segment of the other voice has no
 * ``Name:`` of its own. Each sidecar entry (its text without the prefix, in order) is found in
 * ``body`` after the previous one; where its label differs from the previous entry's and the line
 * before it holds no prefix, a break with its name goes before it. The breaks are display only:
 * offsets into ``body`` (quote highlights) stay as they are. An entry not found in order (another
 * variant, a body that changed) gives no breaks at all.
 */
export function turnBreaks(
  body: string,
  entries: ReadonlyArray<Pick<TranscriptSegment, 'text' | 'speakerLabel' | 'labelInText'>>,
): TurnBreak[] {
  const out: TurnBreak[] = []
  let cursor = 0
  let previous: string | null | undefined
  for (const entry of entries) {
    const words = entry.text.trim()
    if (!words) continue
    const at = body.indexOf(words, cursor)
    if (at < 0) return []
    const label = entry.speakerLabel?.trim() || null
    const stored = entry.labelInText?.trim() || null
    if (stored && label) {
      // The body's own prefix, in the spelling it was stored with, shown as the speaker is.
      const lineStart = body.lastIndexOf('\n', at - 1) + 1
      const line = body.slice(lineStart, at)
      const lead = line.length - line.trimStart().length
      if (
        lineStart >= cursor &&
        TURN_PREFIX_ONLY.test(line) &&
        line.slice(lead).startsWith(`${stored}:`)
      ) {
        out.push({ at: lineStart + lead, replace: stored.length, text: label })
      }
    }
    if (previous !== undefined && label && previous && label !== previous) {
      const lineStart = body.lastIndexOf('\n', at - 1) + 1
      if (!TURN_PREFIX_ONLY.test(body.slice(lineStart, at))) {
        let gap = at
        while (gap > cursor && /[ \t]/.test(body[gap - 1])) gap--
        out.push({ at: gap, text: `\n${label}:${gap === at ? ' ' : ''}` })
      }
    }
    previous = label
    cursor = at + words.length
  }
  return out
}

/** ``body`` with the breaks shown, as the viewer renders it. */
export function applyTurnBreaks(body: string, breaks: ReadonlyArray<TurnBreak>): string {
  let out = ''
  let from = 0
  for (const b of breaks) {
    out += body.slice(from, b.at) + b.text
    from = b.at + (b.replace ?? 0)
  }
  return out + body.slice(from)
}

/** Highlight runs over ``body`` with the breaks inserted as plain runs; marks keep their words. */
export function runsWithTurnBreaks(
  runs: ReadonlyArray<TranscriptHighlightSegment>,
  breaks: ReadonlyArray<TurnBreak>,
): TranscriptHighlightSegment[] {
  const out: TranscriptHighlightSegment[] = []
  let offset = 0
  let next = 0
  let skip = 0
  for (const run of runs) {
    let rest = run.text
    for (;;) {
      if (skip > 0) {
        // The characters an edit replaces may run over into the next run (a mark over a prefix).
        const dropped = Math.min(skip, rest.length)
        rest = rest.slice(dropped)
        offset += dropped
        skip -= dropped
        if (skip > 0) break
      }
      if (next >= breaks.length || breaks[next].at > offset + rest.length) break
      const cut = breaks[next].at - offset
      if (cut > 0) out.push({ type: run.type, text: rest.slice(0, cut) })
      out.push({ type: 'text', text: breaks[next].text })
      rest = rest.slice(cut)
      offset += cut
      skip = breaks[next].replace ?? 0
      next++
    }
    if (rest) out.push({ type: run.type, text: rest })
    offset += rest.length
  }
  for (; next < breaks.length; next++) out.push({ type: 'text', text: breaks[next].text })
  return out
}

export function transcriptExceedsMaxBytes(
  contentLengthHeader: string | null,
  bodyByteLength: number,
  maxBytes: number,
): boolean {
  if (bodyByteLength > maxBytes) {
    return true
  }
  if (contentLengthHeader == null || !contentLengthHeader.trim()) {
    return false
  }
  const n = Number(contentLengthHeader.trim())
  return Number.isFinite(n) && n > maxBytes
}

export type TranscriptHighlightParts = {
  before: string
  highlight: string
  after: string
}

/** Interleaved plain / highlighted runs for multi-span GI quotes (e.g. one insight, many SUPPORTED_BY). */
export type TranscriptHighlightSegment =
  | { type: 'text'; text: string }
  | { type: 'mark'; text: string }

function clampGiCharSliceBounds(
  textLength: number,
  charStart: unknown,
  charEnd: unknown,
): { start: number; end: number } | null {
  if (textLength === 0) {
    return null
  }
  let start = toFiniteNumber(charStart)
  let end = toFiniteNumber(charEnd)
  if (start == null && end == null) {
    return null
  }
  if (start == null) {
    start = 0
  }
  if (end == null) {
    end = textLength
  }
  start = Math.max(0, Math.min(textLength, Math.floor(start)))
  end = Math.max(0, Math.min(textLength, Math.floor(end)))
  if (end < start) {
    const t = start
    start = end
    end = t
  }
  if (start === 0 && end === 0 && textLength > 0) {
    return null
  }
  return { start, end }
}

/**
 * Split full transcript for display with a highlighted GI quote span (character offsets).
 * Returns null if no usable range. Clamps to `text.length`; uses half-open [start, end).
 */
export function splitTranscriptAroundHighlight(
  text: string,
  charStart: unknown,
  charEnd: unknown,
): TranscriptHighlightParts | null {
  const len = text.length
  const b = clampGiCharSliceBounds(len, charStart, charEnd)
  if (!b) {
    return null
  }
  const { start, end } = b
  return {
    before: text.slice(0, start),
    highlight: text.slice(start, end),
    after: text.slice(end),
  }
}

/**
 * Build body segments with merged, non-overlapping ``<mark>`` runs (sorted by start).
 * Skips empty spans. Returns null if nothing to highlight.
 */
export function buildTranscriptHighlightSegments(
  text: string,
  ranges: ReadonlyArray<{ charStart: unknown; charEnd: unknown }>,
): TranscriptHighlightSegment[] | null {
  const len = text.length
  if (len === 0 || ranges.length === 0) {
    return null
  }
  const intervals: { start: number; end: number }[] = []
  for (const r of ranges) {
    const b = clampGiCharSliceBounds(len, r.charStart, r.charEnd)
    if (b != null && b.start < b.end) {
      intervals.push(b)
    }
  }
  if (intervals.length === 0) {
    return null
  }
  intervals.sort((a, b) => a.start - b.start || a.end - b.end)
  const merged: { start: number; end: number }[] = []
  for (const iv of intervals) {
    const prev = merged[merged.length - 1]
    if (!prev || iv.start > prev.end) {
      merged.push({ start: iv.start, end: iv.end })
    } else {
      prev.end = Math.max(prev.end, iv.end)
    }
  }
  const segments: TranscriptHighlightSegment[] = []
  let c = 0
  for (const { start, end } of merged) {
    if (start > c) {
      segments.push({ type: 'text', text: text.slice(c, start) })
    }
    const hl = text.slice(start, end)
    if (hl.length > 0) {
      segments.push({ type: 'mark', text: hl })
    }
    c = end
  }
  if (c < len) {
    segments.push({ type: 'text', text: text.slice(c) })
  }
  return segments.some((s) => s.type === 'mark') ? segments : null
}

export function formatSegmentTimeRange(s: TranscriptSegment): string {
  const a = Number.isFinite(s.startSec) ? s.startSec.toFixed(1) : '?'
  const b = Number.isFinite(s.endSec) ? s.endSec.toFixed(1) : '?'
  return `${a}s – ${b}s`
}
