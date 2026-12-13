import type { Core } from 'cytoscape'

import { SELECTION_DIM_TRANSITION_MAX_NODES } from './cyGraphStylesheet'

/**
 * Calls `restyle(nodeCount)` when nodes added or removed after the build (expand, collapse) take
 * the graph across {@link SELECTION_DIM_TRANSITION_MAX_NODES}, so the stylesheet can be rebuilt
 * with or without the select dim's transition. One check per batch of adds: an expand adds its
 * elements one call at a time. Returns the function that stops watching.
 */
export function watchSelectionDimTransition(core: Core, restyle: (nodeCount: number) => void): () => void {
  const over = () => core.nodes().length > SELECTION_DIM_TRANSITION_MAX_NODES
  let wasOver = over()
  let queued = false
  const check = () => {
    queued = false
    if (core.destroyed()) return
    const now = over()
    if (now === wasOver) return
    wasOver = now
    restyle(core.nodes().length)
  }
  const onChange = () => {
    if (queued) return
    queued = true
    queueMicrotask(check)
  }
  core.on('add remove', 'node', onChange)
  return () => core.off('add remove', 'node', onChange)
}
