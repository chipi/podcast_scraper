import { defineStore } from 'pinia'
import { ref } from 'vue'

/** Tracks cross-episode graph expansion (seed cy id -> appended artifact paths). */
export const useGraphExpansionStore = defineStore('graphExpansion', () => {
  const expandedBySeed = ref<Record<string, { addedRelPaths: string[] }>>({})
  const truncationLine = ref<string | null>(null)
  const expansionBusyCyId = ref<string | null>(null)
  /**
   * Whether the latest graph load was started by an expand (set as each load starts). A build's
   * graph-shown hooks read it to skip work an expand did not ask for: Studio's sibling merge added
   * ~650 nodes ~15 s after an expand on the walk graph (S7, 2026-12-13). It holds after the expand
   * ends, since the last chunk's hook can run after that, until a load outside an expand starts.
   */
  const lastLoadWasExpand = ref(false)

  /** Probe result: ``node-episodes`` would append GI/KG not already in ``selectedRelPaths``. */
  const corpusBeyondByCyId = ref<Record<string, boolean>>({})
  /** Bumped when selection or corpus root changes so in-flight probes ignore stale commits. */
  const corpusBeyondProbeGen = ref(0)

  function isExpanded(seedCyId: string): boolean {
    return Boolean(expandedBySeed.value[seedCyId.trim()])
  }

  function clearTruncationLine(): void {
    truncationLine.value = null
  }

  function setTruncationLine(msg: string | null): void {
    truncationLine.value = msg
  }

  function recordExpand(seedCyId: string, addedRelPaths: string[]): void {
    const id = seedCyId.trim()
    if (!id) {
      return
    }
    expandedBySeed.value = { ...expandedBySeed.value, [id]: { addedRelPaths } }
  }

  async function collapseSeed(seedCyId: string): Promise<void> {
    const id = seedCyId.trim()
    const block = expandedBySeed.value[id]
    if (!block) {
      return
    }
    const { useArtifactsStore } = await import('./artifacts')
    const artifacts = useArtifactsStore()
    await artifacts.removeRelativeArtifacts(block.addedRelPaths)
    const next = { ...expandedBySeed.value }
    delete next[id]
    expandedBySeed.value = next
    truncationLine.value = null
  }

  /**
   * A drawn node re-keyed under its other layer prefix (`k:` to `g:`) keeps its expansion: an
   * expand recorded, the one running and the corpus probe's answer move to the new id. Left under
   * the old id, the seed showed as unexpanded and could not be collapsed (advisor, 2b988edf1).
   */
  function renameSeed(from: string, to: string): void {
    const a = from.trim()
    const b = to.trim()
    if (!a || !b || a === b) return
    if (Object.hasOwn(expandedBySeed.value, a)) {
      const next = { ...expandedBySeed.value, [b]: expandedBySeed.value[a]! }
      delete next[a]
      expandedBySeed.value = next
    }
    if (Object.hasOwn(corpusBeyondByCyId.value, a)) {
      const next = { ...corpusBeyondByCyId.value, [b]: corpusBeyondByCyId.value[a]! }
      delete next[a]
      corpusBeyondByCyId.value = next
    }
    if (expansionBusyCyId.value === a) expansionBusyCyId.value = b
  }

  function setBusy(cyId: string | null): void {
    expansionBusyCyId.value = cyId?.trim() ? cyId.trim() : null
  }

  /** A graph load is starting: it is an expand's while one is busy. */
  function noteLoadStart(): void {
    lastLoadWasExpand.value = expansionBusyCyId.value !== null
  }

  function resetExpansionState(): void {
    expandedBySeed.value = {}
    truncationLine.value = null
    expansionBusyCyId.value = null
    invalidateCorpusBeyondHints()
  }

  function invalidateCorpusBeyondHints(): void {
    corpusBeyondByCyId.value = {}
    corpusBeyondProbeGen.value += 1
  }

  function peekCorpusBeyondProbeGen(): number {
    return corpusBeyondProbeGen.value
  }

  function commitCorpusBeyondProbe(waveGen: number, cyId: string, wouldAppend: boolean): void {
    if (waveGen !== corpusBeyondProbeGen.value) {
      return
    }
    const id = cyId.trim()
    if (!id) {
      return
    }
    corpusBeyondByCyId.value = { ...corpusBeyondByCyId.value, [id]: wouldAppend }
  }

  function corpusBeyondAppendKnown(cyId: string): boolean | undefined {
    const id = cyId.trim()
    if (!id || !Object.hasOwn(corpusBeyondByCyId.value, id)) {
      return undefined
    }
    return corpusBeyondByCyId.value[id]
  }

  return {
    expandedBySeed,
    truncationLine,
    expansionBusyCyId,
    lastLoadWasExpand,
    noteLoadStart,
    isExpanded,
    clearTruncationLine,
    setTruncationLine,
    recordExpand,
    renameSeed,
    collapseSeed,
    setBusy,
    resetExpansionState,
    invalidateCorpusBeyondHints,
    peekCorpusBeyondProbeGen,
    commitCorpusBeyondProbe,
    corpusBeyondAppendKnown,
  }
})
