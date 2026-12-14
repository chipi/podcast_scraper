/**
 * What the graph's layout worker computes (`cyLayoutWorker.ts`), as plain functions the worker and
 * the tests call alike. Each builds a headless cytoscape from the elements the page sent and
 * answers with plain data: node positions, or the ids of the bridge nodes.
 *
 * The page evaluates every function-valued option before sending (`cyWorkerLayout.ts`): the
 * repulsion, edge length and elasticity an extension registers on the page (`graphTypeTraits`)
 * do not exist in the worker, so each element carries its own numbers.
 */
import cytoscape, { type ElementDefinition, type StylesheetJson } from 'cytoscape'
import fcose from 'cytoscape-fcose'

cytoscape.use(fcose)

/** The class a hidden element carries: fcose leaves `display: none` elements out of the layout. */
export const HIDDEN_CLASS = 'gi-layout-hidden'

/** One node's or edge's layout inputs as the page measured them (`cyWorkerLayout.layoutPayload`). */
export interface LayoutData {
  id: string
  parent?: string
  source?: string
  target?: string
  /** Node: inner width, height, padding and border width, so the outer box matches the page's. */
  w?: number
  h?: number
  pad?: number
  bw?: number
  /** Node repulsion; edge ideal length and elasticity. */
  rep?: number
  len?: number
  el?: number
}

export interface LayoutRequest {
  id: number
  kind: 'layout'
  elements: ElementDefinition[]
  /** The layout options less the element functions, which the elements now carry. */
  options: Record<string, unknown>
  /** Where fcose centres the result on the page: the centre of the laid-out elements' box, which
   *  counts an edge reaching outside them, as the copy cannot. */
  centre?: { x: number; y: number }
}

export interface BridgeRequest {
  id: number
  kind: 'bridges'
  elements: ElementDefinition[]
  /** The node ids that may be a bridge (`doApplyBridgeNodeClassSync`'s eligible types). */
  eligible: string[]
  threshold: number
}

export type WorkerRequest = LayoutRequest | BridgeRequest

export type WorkerReply =
  | { id: number; positions: Record<string, { x: number; y: number }> }
  | { id: number; bridges: string[] }
  | { id: number; error: string }

const STYLE: StylesheetJson = [
  {
    selector: 'node',
    style: {
      width: 'data(w)',
      height: 'data(h)',
      padding: 'data(pad)',
      'border-width': 'data(bw)',
    },
  },
  { selector: `.${HIDDEN_CLASS}`, style: { display: 'none' } },
]

/** The non-parent nodes' positions after the page's fcose options ran on `elements`. */
export function layoutPositions(request: LayoutRequest): Record<string, { x: number; y: number }> {
  const cy = cytoscape({
    headless: true,
    styleEnabled: true,
    style: STYLE,
    elements: request.elements,
    // Keep the page's positions at construction: the default layout (and `null` too, measured)
    // moved the copy's nodes onto a diagonal, so fcose with randomize false started from there and
    // not from the page's positions, as it does on the page (S7, 2026-12-13).
    layout: { name: 'preset' },
  })
  // fcose recentres on the collection's box only when no node is fixed (relocateComponent).
  const fixed = request.options.fixedNodeConstraint
  const centre = Array.isArray(fixed) && fixed.length > 0 ? undefined : request.centre
  const box = cy.elements().boundingBox()
  const dx = centre ? centre.x - (box.x1 + box.w / 2) : 0
  const dy = centre ? centre.y - (box.y1 + box.h / 2) : 0
  cy.layout({
    ...request.options,
    name: 'fcose',
    animate: false,
    fit: false,
    nodeRepulsion: (n: cytoscape.NodeSingular) => Number(n.data('rep')),
    idealEdgeLength: (e: cytoscape.EdgeSingular) => Number(e.data('len')),
    edgeElasticity: (e: cytoscape.EdgeSingular) => Number(e.data('el')),
  } as never).run()
  const out: Record<string, { x: number; y: number }> = {}
  cy.nodes().forEach((n) => {
    // fcose on the page lays out no display:none node; shifted, it drifted on every layout.
    if (!n.isParent() && !n.hasClass(HIDDEN_CLASS)) {
      const p = n.position()
      out[n.id()] = { x: p.x + dx, y: p.y + dy }
    }
  })
  cy.destroy()
  return out
}

/** Of `request.eligible`, the nodes whose normalised betweenness reaches the threshold. */
export function bridgeIds(request: BridgeRequest): string[] {
  const cy = cytoscape({ headless: true, elements: request.elements })
  const bc = cy.elements().betweennessCentrality({ directed: false })
  const out = request.eligible.filter((id) => {
    const node = cy.getElementById(id)
    if (node.empty()) return false
    const score = bc.betweennessNormalized(node)
    return Number.isFinite(score) && score >= request.threshold
  })
  cy.destroy()
  return out
}

/** The worker's answer to one request; an error is an answer too, so the page never waits. */
export function answer(request: WorkerRequest): WorkerReply {
  try {
    if (request.kind === 'layout') return { id: request.id, positions: layoutPositions(request) }
    return { id: request.id, bridges: bridgeIds(request) }
  } catch (e) {
    return { id: request.id, error: e instanceof Error ? e.message : String(e) }
  }
}
