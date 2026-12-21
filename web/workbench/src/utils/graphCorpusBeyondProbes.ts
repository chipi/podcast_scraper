/**
 * The corpus probe wave behind the teal "more episodes" ring: for each expandable node, whether a
 * cross-episode expand would load artifacts the graph does not hold yet.
 *
 * Probes run a few at a time and the hints are applied once per chunk of answers. Applying them
 * after every answer restyled and redrew the whole canvas once per probe: 280 probes kept the main
 * thread busy for about 50 s after the walk graph's first draw (S7, 2026-12-13).
 */
export interface CorpusBeyondProbeWave {
  candidates: readonly string[]
  /** Whether an expand of this node would append artifacts outside the graph; `signal` aborts once
   *  the wave is stale, so a superseded wave leaves no request open. */
  probe: (cyId: string, signal: AbortSignal) => Promise<boolean>
  commit: (cyId: string, wouldAppend: boolean) => void
  /** Re-apply the hint classes; called once per chunk of committed answers. */
  apply: () => void
  /** True once the wave is superseded (a reload, another graph): stop without applying. */
  stale: () => boolean
  concurrency?: number
  chunk?: number
}

export const CORPUS_BEYOND_PROBE_CONCURRENCY = 6
export const CORPUS_BEYOND_PROBE_CHUNK = 48
/** How often a running wave checks `stale()` to abort its probes in flight. */
const STALE_POLL_MS = 50

export async function runCorpusBeyondProbeWave(wave: CorpusBeyondProbeWave): Promise<void> {
  const concurrency = Math.max(1, wave.concurrency ?? CORPUS_BEYOND_PROBE_CONCURRENCY)
  const chunk = Math.max(1, wave.chunk ?? CORPUS_BEYOND_PROBE_CHUNK)
  const abort = new AbortController()
  const poll = setInterval(() => {
    if (wave.stale()) abort.abort()
  }, STALE_POLL_MS)
  try {
    await probeChunks(wave, concurrency, chunk, abort.signal)
  } finally {
    clearInterval(poll)
    abort.abort()
  }
}

async function probeChunks(
  wave: CorpusBeyondProbeWave,
  concurrency: number,
  chunk: number,
  signal: AbortSignal,
): Promise<void> {
  for (let start = 0; start < wave.candidates.length; start += chunk) {
    const ids = wave.candidates.slice(start, start + chunk)
    let next = 0
    const worker = async (): Promise<void> => {
      while (next < ids.length && !wave.stale()) {
        const id = ids[next++]
        let would: boolean
        try {
          would = await wave.probe(id, signal)
        } catch {
          would = false
        }
        if (wave.stale()) return
        wave.commit(id, would)
      }
    }
    await Promise.all(Array.from({ length: Math.min(concurrency, ids.length) }, worker))
    if (wave.stale()) return
    wave.apply()
  }
}
