import cytoscape, { type Core } from 'cytoscape'
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  GRAPH_LABEL_ZOOM_NONE_MAX,
  GRAPH_LABEL_ZOOM_SHORT_MAX,
  prefersReducedMotionQuery,
  syncGraphLabelTierClasses,
  syncGraphNodeVisibilityTierClasses,
} from './cyGraphLabelTier'

const LABEL_TIER_CLASSES = 'graph-label-tier-none graph-label-tier-short graph-label-tier-full'

/**
 * Minimal stub of the Cytoscape `Core`/`NodeCollection` surface touched by
 * `syncGraphLabelTierClasses`: `zoom()`, `batch(fn)`, and
 * `nodes().removeClass()/addClass()`.
 */
function makeCore(zoom: number) {
  const removeClass = vi.fn().mockReturnThis()
  const addClass = vi.fn().mockReturnThis()
  const nodes = { removeClass, addClass }
  const core = {
    zoom: vi.fn(() => zoom),
    nodes: vi.fn(() => nodes),
    batch: vi.fn((fn: () => void) => fn()),
  }
  return { core: core as unknown as Core, raw: core, nodes, removeClass, addClass }
}

describe('cyGraphLabelTier', () => {
  it('exports zoom breakpoints aligned with VIEWER_GRAPH_SPEC §3.5', () => {
    expect(GRAPH_LABEL_ZOOM_NONE_MAX).toBe(0.5)
    expect(GRAPH_LABEL_ZOOM_SHORT_MAX).toBe(1.0)
  })

  describe('prefersReducedMotionQuery', () => {
    afterEach(() => {
      vi.unstubAllGlobals()
      vi.restoreAllMocks()
    })

    it('returns a boolean', () => {
      expect(typeof prefersReducedMotionQuery()).toBe('boolean')
    })

    it('returns false when window is undefined (SSR)', () => {
      vi.stubGlobal('window', undefined)
      expect(prefersReducedMotionQuery()).toBe(false)
    })

    it('returns false when matchMedia is not a function', () => {
      vi.stubGlobal('window', {})
      expect(prefersReducedMotionQuery()).toBe(false)
    })

    it('returns true when the reduce media query matches', () => {
      const matchMedia = vi.fn(() => ({ matches: true }))
      vi.stubGlobal('window', { matchMedia })
      expect(prefersReducedMotionQuery()).toBe(true)
      expect(matchMedia).toHaveBeenCalledWith('(prefers-reduced-motion: reduce)')
    })

    it('returns false when the reduce media query does not match', () => {
      vi.stubGlobal('window', { matchMedia: vi.fn(() => ({ matches: false })) })
      expect(prefersReducedMotionQuery()).toBe(false)
    })
  })

  describe('syncGraphLabelTierClasses', () => {
    it('assigns the none tier below the none-max breakpoint', () => {
      const { core, nodes, removeClass, addClass } = makeCore(0.49)
      syncGraphLabelTierClasses(core)
      expect(removeClass).toHaveBeenCalledWith(LABEL_TIER_CLASSES)
      expect(addClass).toHaveBeenCalledWith('graph-label-tier-none')
      void nodes
    })

    it('assigns the short tier exactly at the none-max boundary (inclusive)', () => {
      const { core, addClass } = makeCore(GRAPH_LABEL_ZOOM_NONE_MAX)
      syncGraphLabelTierClasses(core)
      expect(addClass).toHaveBeenCalledWith('graph-label-tier-short')
    })

    it('assigns the short tier between the breakpoints', () => {
      const { core, addClass } = makeCore(0.75)
      syncGraphLabelTierClasses(core)
      expect(addClass).toHaveBeenCalledWith('graph-label-tier-short')
    })

    it('assigns the short tier exactly at the short-max boundary (inclusive)', () => {
      const { core, addClass } = makeCore(GRAPH_LABEL_ZOOM_SHORT_MAX)
      syncGraphLabelTierClasses(core)
      expect(addClass).toHaveBeenCalledWith('graph-label-tier-short')
    })

    it('assigns the full tier just above the short-max boundary', () => {
      const { core, addClass } = makeCore(1.01)
      syncGraphLabelTierClasses(core)
      expect(addClass).toHaveBeenCalledWith('graph-label-tier-full')
    })

    it('assigns the full tier at high zoom', () => {
      const { core, addClass } = makeCore(5)
      syncGraphLabelTierClasses(core)
      expect(addClass).toHaveBeenCalledWith('graph-label-tier-full')
    })

    it('removes all tier classes before adding, inside a batch', () => {
      const { core, raw, removeClass, addClass } = makeCore(0.75)
      syncGraphLabelTierClasses(core)
      expect(raw.batch).toHaveBeenCalledTimes(1)
      expect(removeClass).toHaveBeenCalledWith(LABEL_TIER_CLASSES)
      // removeClass must run before addClass so exactly one tier remains.
      expect(removeClass.mock.invocationCallOrder[0]).toBeLessThan(
        addClass.mock.invocationCallOrder[0],
      )
    })
  })

  describe('syncGraphNodeVisibilityTierClasses (tier 6-2)', () => {
    /* Same MockCore as `syncGraphLabelTierClasses` above but the target
     * NodeCollection comes from a specific selector, so we track the
     * selector string that was passed to `core.nodes()`. */
    function makeVisibilityCore(zoom: number) {
      const addClass = vi.fn().mockReturnThis()
      const removeClass = vi.fn().mockReturnThis()
      const targets = { addClass, removeClass }
      const nodesFn = vi.fn(() => targets)
      const core = {
        zoom: vi.fn(() => zoom),
        nodes: nodesFn,
        batch: vi.fn((fn: () => void) => fn()),
      }
      return { core: core as unknown as Core, nodesFn, targets, addClass, removeClass, raw: core }
    }

    it('wraps its work in a single batch()', () => {
      const { core, raw } = makeVisibilityCore(0.5)
      syncGraphNodeVisibilityTierClasses(core)
      expect(raw.batch).toHaveBeenCalledTimes(1)
    })

    /* A real headless core: two Insights hang off an episode, one Insight edge reaches a topic. */
    function realCore() {
      const cy = cytoscape({ headless: true, styleEnabled: true })
      cy.add([
        { data: { id: 'ep', type: 'Episode' } },
        { data: { id: 'topic', type: 'Topic' } },
        { data: { id: 'i1', type: 'Insight' } },
        { data: { id: 'i2', type: 'Insight' } },
        { data: { id: 'e1', source: 'i1', target: 'ep' } },
        { data: { id: 'e2', source: 'i2', target: 'ep' } },
        { data: { id: 'e3', source: 'i1', target: 'topic' } },
        { data: { id: 'e4', source: 'ep', target: 'topic' } },
      ])
      return cy
    }
    const hiddenEdges = (cy: Core) => cy.edges('.graph-edge-zoom-hidden').map((e) => e.id()).sort()

    it('hides the edges of a faded node too, and shows them again above its zoom', async () => {
      // S7 (2026-12-13): a node at opacity 0 does not hide its edges (cytoscape's edge visible()
      // checks its ends' display, not their opacity), so a faded Insight's ~10 edges were drawn.
      const { graphTypeTraits } = await import('../extensions')
      graphTypeTraits.register({ id: 'zh', zoomHidden: { types: ['Insight'], minZoom: 1 } })
      try {
        const cy = realCore()
        cy.zoom(0.5)
        syncGraphNodeVisibilityTierClasses(cy)
        expect(hiddenEdges(cy)).toEqual(['e1', 'e2', 'e3'])
        cy.zoom(2)
        syncGraphNodeVisibilityTierClasses(cy)
        expect(hiddenEdges(cy)).toEqual([])
        expect(cy.nodes('.graph-node-zoom-hidden').length).toBe(0)
      } finally {
        graphTypeTraits.reset()
      }
    })

    it('with resyncEdges, hides an edge added to a node already faded', async () => {
      const { graphTypeTraits } = await import('../extensions')
      graphTypeTraits.register({ id: 'zh', zoomHidden: { types: ['Insight'], minZoom: 1 } })
      try {
        const cy = realCore()
        cy.zoom(0.5)
        syncGraphNodeVisibilityTierClasses(cy)
        cy.add([{ data: { id: 'late', type: 'Topic' } }, { data: { id: 'e5', source: 'i2', target: 'late' } }])
        syncGraphNodeVisibilityTierClasses(cy)
        expect(hiddenEdges(cy)).not.toContain('e5')
        syncGraphNodeVisibilityTierClasses(cy, { resyncEdges: true })
        expect(hiddenEdges(cy)).toEqual(['e1', 'e2', 'e3', 'e5'])
      } finally {
        graphTypeTraits.reset()
      }
    })

    it('hides an extension’s types below its own zoom, and shows them above it', async () => {
      const { graphTypeTraits } = await import('../extensions')
      graphTypeTraits.register({ id: 't', zoomHidden: { types: ['Claim', 'Evidence'], minZoom: 1.5 } })
      try {
        const cy = cytoscape({ headless: true, styleEnabled: true })
        cy.add([
          { data: { id: 'c', type: 'Claim' } },
          { data: { id: 'v', type: 'Evidence' } },
          { data: { id: 'o', type: 'Topic' } },
        ])
        const faded = () => cy.nodes('.graph-node-zoom-hidden').map((n) => n.id()).sort()
        cy.zoom(1.2)
        syncGraphNodeVisibilityTierClasses(cy)
        expect(faded()).toEqual(['c', 'v'])
        cy.zoom(2.0)
        syncGraphNodeVisibilityTierClasses(cy)
        expect(faded()).toEqual([])
      } finally {
        graphTypeTraits.reset()
      }
    })
  })
})
