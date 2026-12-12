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
  })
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
    if (!n.isParent()) {
      const p = n.position()
      out[n.id()] = { x: p.x, y: p.y }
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
