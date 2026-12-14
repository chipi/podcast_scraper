/**
 * Zoom-driven graph label tiers (WIP §3.5). Shared by main GraphCanvas and rail minimap preview.
 *
 * Two orthogonal responsibilities live here:
 * 1. ``syncGraphLabelTierClasses`` — hide/short/full label rendering as a
 *    function of zoom (thresholds ``GRAPH_LABEL_ZOOM_NONE_MAX`` +
 *    ``GRAPH_LABEL_ZOOM_SHORT_MAX``).
 * 2. ``syncGraphNodeVisibilityTierClasses`` — Tier 6 declutter: hide the node
 *    types a build declares in ``graphTypeTraits.zoomHidden`` below its
 *    ``minZoom``, so the overview isn't drowned in high-count dots.
 *
 * Prose reference: ``docs/guides/GRAPH_VISUALIZATION_GUIDE.md`` §Node
 * encoding §4 (zoom-gated tier reshape) + §5 (zoom-gated visibility).
 */
import type { Core } from 'cytoscape'
import { graphTypeTraits } from '../extensions'

/** Below this zoom, labels are hidden (`graph-label-tier-none`). */
export const GRAPH_LABEL_ZOOM_NONE_MAX = 0.5

/** Through this zoom (inclusive), short-tier rules apply (`graph-label-tier-short`). */
export const GRAPH_LABEL_ZOOM_SHORT_MAX = 1.0

const LABEL_TIER_CLASSES =
  'graph-label-tier-none graph-label-tier-short graph-label-tier-full' as const

export type GraphLabelTierClass =
  | 'graph-label-tier-none'
  | 'graph-label-tier-short'
  | 'graph-label-tier-full'

/** `prefers-reduced-motion: reduce` for Cytoscape transition toggles (SSR-safe). */
export function prefersReducedMotionQuery(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

/** Assign exactly one of the mutually exclusive `graph-label-tier-*` classes on every node. */
export function syncGraphLabelTierClasses(core: Core): void {
  const z = core.zoom()
  let tier: GraphLabelTierClass
  if (z < GRAPH_LABEL_ZOOM_NONE_MAX) {
    tier = 'graph-label-tier-none'
  } else if (z <= GRAPH_LABEL_ZOOM_SHORT_MAX) {
    tier = 'graph-label-tier-short'
  } else {
    tier = 'graph-label-tier-full'
  }
  core.batch(() => {
    core.nodes().removeClass(LABEL_TIER_CLASSES)
    core.nodes().addClass(tier)
  })
}

/** Class the stylesheet paints as `opacity: 0` + `text-opacity: 0` + `events: no` (no
 *  `visibility` rule). Once the fade ends, cytoscape's `visible()` is false for the node. */
export type GraphNodeVisibilityClass = 'graph-node-zoom-hidden'

/** graph-v3 tier 6-2 — apply the zoom-gated visibility class to the node types a build declares
 *  in `graphTypeTraits.zoomHidden`, below its `minZoom`. Called from the same zoom listener that
 *  drives `syncGraphLabelTierClasses`.
 *
 *  The faded nodes' edges get `graph-edge-zoom-hidden` (opacity 0): a node's opacity does not hide
 *  its edges (cytoscape's edge `visible()` checks its ends' display only), and on the walk corpus
 *  the faded Insights carry most edges (S7, 2026-12-13). The edges are recomputed when a node's
 *  class flips, or on `resyncEdges` (after a layout pass, which may have added edges to nodes
 *  already faded); on other zoom ticks nothing is touched. */
export function syncGraphNodeVisibilityTierClasses(core: Core, opts: { resyncEdges?: boolean } = {}): void {
  const z = core.zoom()
  core.batch(() => {
    let flipped = false
    for (const t of graphTypeTraits.list()) {
      if (!t.zoomHidden?.types.length) continue
      const sel = t.zoomHidden.types.map((type) => `[type = "${type}"]`).join(', ')
      const hide = z < t.zoomHidden.minZoom
      const flip = core.nodes(sel).filter((n) => n.hasClass('graph-node-zoom-hidden') !== hide)
      if (flip.empty()) continue
      flipped = true
      if (hide) flip.addClass('graph-node-zoom-hidden')
      else flip.removeClass('graph-node-zoom-hidden')
    }
    if (!flipped && !opts.resyncEdges) return
    const want = core.nodes('.graph-node-zoom-hidden').connectedEdges()
    const have = core.edges('.graph-edge-zoom-hidden')
    have.difference(want).removeClass('graph-edge-zoom-hidden')
    want.difference(have).addClass('graph-edge-zoom-hidden')
  })
}
