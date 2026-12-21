import { describe, expect, it } from 'vitest'

import { runCorpusBeyondProbeWave } from './graphCorpusBeyondProbes'

const ids = (n: number) => Array.from({ length: n }, (_, i) => `topic:t${i}`)

describe('runCorpusBeyondProbeWave', () => {
  it('applies the hints once per chunk of answers, not once per probe', async () => {
    // One application per answer restyled and redrew the walk graph 280 times after the first draw:
    // the main thread was busy from 20 s to 75 s (S7, 2026-12-13).
    let applied = 0
    const committed: Record<string, boolean> = {}
    await runCorpusBeyondProbeWave({
      candidates: ids(50),
      probe: async (id) => id.endsWith('7'),
      commit: (id, would) => void (committed[id] = would),
      apply: () => void (applied += 1),
      stale: () => false,
      concurrency: 4,
      chunk: 24,
    })
    expect(applied).toBe(3)
    expect(Object.keys(committed)).toHaveLength(50)
    expect(committed['topic:t7']).toBe(true)
    expect(committed['topic:t8']).toBe(false)
  })

  it('keeps at most `concurrency` probes in flight', async () => {
    let inFlight = 0
    let most = 0
    await runCorpusBeyondProbeWave({
      candidates: ids(30),
      probe: async () => {
        inFlight += 1
        most = Math.max(most, inFlight)
        await new Promise((r) => setTimeout(r, 1))
        inFlight -= 1
        return false
      },
      commit: () => {},
      apply: () => {},
      stale: () => false,
      concurrency: 5,
      chunk: 30,
    })
    expect(most).toBe(5)
  })

  it('commits a failed probe as nothing beyond the graph', async () => {
    const committed: Record<string, boolean> = {}
    await runCorpusBeyondProbeWave({
      candidates: ['topic:a', 'topic:b'],
      probe: async (id) => {
        if (id === 'topic:a') throw new Error('offline')
        return true
      },
      commit: (id, would) => void (committed[id] = would),
      apply: () => {},
      stale: () => false,
    })
    expect(committed).toEqual({ 'topic:a': false, 'topic:b': true })
  })

  it('stops probing and applies nothing once the wave is stale', async () => {
    let probed = 0
    let applied = 0
    let stale = false
    await runCorpusBeyondProbeWave({
      candidates: ids(40),
      probe: async () => {
        probed += 1
        if (probed === 3) stale = true
        return true
      },
      commit: () => {},
      apply: () => void (applied += 1),
      stale: () => stale,
      concurrency: 1,
      chunk: 10,
    })
    expect(probed).toBe(3)
    expect(applied).toBe(0)
  })

  it('aborts the probes in flight once the wave is stale', async () => {
    // After a reload the old wave's probes kept their requests open: 462 to 467 requests on
    // 30d to 90d against 452 before probes ran six at a time (S7, 2026-12-13).
    let stale = false
    let started = 0
    let aborted = 0
    await runCorpusBeyondProbeWave({
      candidates: ids(20),
      probe: (_id, signal) =>
        new Promise<boolean>((resolve, reject) => {
          started += 1
          if (started === 3) setTimeout(() => (stale = true), 5)
          signal.addEventListener('abort', () => {
            aborted += 1
            reject(new Error('aborted'))
          })
        }),
      commit: () => {},
      apply: () => {},
      stale: () => stale,
      concurrency: 3,
      chunk: 20,
    })
    expect(started).toBe(3)
    expect(aborted).toBe(3)
  })
})

