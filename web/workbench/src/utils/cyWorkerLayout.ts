/**
 * `fcose-worker`: the graph's fcose layout run in a Web Worker, so a large graph no longer holds the
 * page. On the walk corpus's 2,334-node graph fcose held the main thread for 20 s, and nothing on
 * the page (the "Laying out graph…" overlay included) could paint until it ended (S6, 2026-12-12).
 * Raising or capping `numIter` cannot help there: cose-base iterates at least 5 x the node count.
 *
 * It is a cytoscape layout like fcose, so a caller keeps `layout(spec).one('layoutstop', …).run()`
 * and `stop()`, and the handoff FSM's `layoutstop` arrives as before, once the worker answers. The
 * page measures what fcose reads from each element (its box, padding, `display`) and evaluates the
 * function-valued options here, where the extensions registered them; the worker lays the copy out
 * (`cyWorkerLayoutCore.ts`) and the positions are applied with `layoutPositions`, which emits
 * `layoutstart`, `layoutready` and `layoutstop` as the built-in layouts do.
 *
 * A layout of part of the graph (expand's append, the `:visible` re-layout) runs in the worker too
 * (S7, 2026-12-13). The copy holds what fcose itself lays out on the page: the collection's nodes, a
 * node whose parent is outside it as top-level, and only the edges with both ends inside it (fcose
 * drops the others, `processEdges`). Nodes outside it are never moved. It runs fcose on the page
 * when there is no `Worker` (unit tests, an old browser).
 *
 * `bridgeIdsOffThread` does the same for the bridge pass's betweenness centrality.
 */
import cytoscape, {
  type Collection,
  type Core,
  type EdgeSingular,
  type ElementDefinition,
  type NodeSingular,
} from 'cytoscape'
import {
  HIDDEN_CLASS,
  type BridgeRequest,
  type LayoutData,
  type LayoutRequest,
  type WorkerReply,
} from './cyWorkerLayoutCore'

export const WORKER_LAYOUT = 'fcose-worker'

/** The graph container's count of layouts the worker computed, so an e2e run can tell the worker
 *  path from the on-page fallback: both end in the same `layoutstop`. */
export const WORKER_LAYOUTS_ATTR = 'data-gi-worker-layouts'

function countWorkerLayout(cy: Core): void {
  const el = cy.container()
  if (!el) return
  el.setAttribute(WORKER_LAYOUTS_ATTR, String(Number(el.getAttribute(WORKER_LAYOUTS_ATTR) ?? 0) + 1))
}

type ElementFn<T> = number | ((ele: T) => number)

let worker: Worker | null | undefined
let nextId = 1
/** Each request the worker has not answered, kept so a stop can re-post the others. */
const waiting = new Map<number, { message: LayoutRequest | BridgeRequest; done: (reply: WorkerReply) => void }>()

function layoutWorker(): Worker | null {
  if (worker !== undefined) return worker
  try {
    worker =
      typeof Worker === 'undefined'
        ? null
        : new Worker(new URL('./cyLayoutWorker.ts', import.meta.url), { type: 'module' })
  } catch {
    worker = null
  }
  if (worker) {
    worker.onmessage = (event: MessageEvent<WorkerReply>) => {
      const pending = waiting.get(event.data.id)
      waiting.delete(event.data.id)
      pending?.done(event.data)
    }
    worker.onerror = () => endWorker('the layout worker failed')
  }
  return worker
}

/** The worker failed: every request waiting on it gets an error (its caller falls back). */
function endWorker(reason: string): void {
  worker?.terminate()
  worker = undefined
  const pending = [...waiting]
  waiting.clear()
  for (const [id, { done }] of pending) done({ id, error: reason })
}

/**
 * Drops request `id`. A worker computes one request at a time and cannot be interrupted, so the
 * worker is ended to stop the work; the requests still waiting are posted again to a fresh one.
 * Erroring them, as a failure does, ran another layout's fcose on the page and dropped a bridge
 * request (advisor, 08390e6cd).
 */
function cancel(id: number): void {
  if (!waiting.delete(id)) return
  worker?.terminate()
  worker = undefined
  if (waiting.size === 0) return
  const w = layoutWorker()
  if (!w) {
    endWorker('the layout worker could not be restarted')
    return
  }
  for (const { message } of waiting.values()) w.postMessage(message)
}

function ask<R extends LayoutRequest | BridgeRequest>(
  w: Worker,
  request: Omit<R, 'id'>,
  done: (reply: WorkerReply) => void,
): number {
  const id = nextId++
  const message = { ...request, id } as R
  waiting.set(id, { message, done })
  w.postMessage(message)
  return id
}

function valueOf<T>(fn: ElementFn<T> | undefined, ele: T, fallback: number): number {
  const v = typeof fn === 'function' ? fn(ele) : fn
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback
}

function px(value: unknown): number {
  const n = parseFloat(String(value ?? 0))
  return Number.isFinite(n) ? n : 0
}

/** The elements as the worker needs them: what fcose reads from each, measured on the page, and
 *  only what fcose lays out of `eles` (no parent or edge end outside it). */
export function layoutPayload(
  eles: Collection,
  options: Record<string, unknown>,
): ElementDefinition[] {
  const inside = new Set(eles.nodes().map((n) => n.id()))
  const rep = options.nodeRepulsion as ElementFn<NodeSingular> | undefined
  const len = options.idealEdgeLength as ElementFn<EdgeSingular> | undefined
  const el = options.edgeElasticity as ElementFn<EdgeSingular> | undefined
  const out: ElementDefinition[] = []
  eles.nodes().forEach((n) => {
    const data: LayoutData = {
      id: n.id(),
      w: n.width(),
      h: n.height(),
      pad: px(n.css('padding')),
      bw: px(n.css('border-width')),
      rep: valueOf(rep, n, 4500),
    }
    const parent = n.parent()
    if (parent.nonempty() && inside.has(parent.first().id())) data.parent = parent.first().id()
    const p = n.position()
    out.push({
      group: 'nodes',
      data,
      position: { x: p.x, y: p.y },
      classes: n.css('display') === 'none' ? HIDDEN_CLASS : undefined,
    })
  })
  eles.edges().forEach((e) => {
    if (!inside.has(e.source().id()) || !inside.has(e.target().id())) return
    const data: LayoutData = {
      id: e.id(),
      source: e.source().id(),
      target: e.target().id(),
      len: valueOf(len, e, 50),
      el: valueOf(el, e, 0.45),
    }
    out.push({
      group: 'edges',
      data,
      classes: e.css('display') === 'none' ? HIDDEN_CLASS : undefined,
    })
  })
  return out
}

/** The options a worker can receive: no functions, no collections, no core. */
function plainOptions(options: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(options)) {
    if (k === 'eles' || k === 'cy' || k === 'name' || typeof v === 'function') continue
    if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
      if (Object.getPrototypeOf(v) !== Object.prototype) continue
    }
    out[k] = v
  }
  return out
}

interface LayoutOptions extends Record<string, unknown> {
  eles: Collection
  cy: Core
}

interface WorkerLayoutThis {
  options: LayoutOptions
  stopped?: boolean
  requestId?: number
  inPage?: { run: () => unknown; stop: () => unknown }
  emit: (type: string) => void
}

function WorkerLayout(this: WorkerLayoutThis, options: LayoutOptions) {
  this.options = options
}

WorkerLayout.prototype.run = function run(this: WorkerLayoutThis) {
  const options = this.options
  const eles = options.eles
  const w = layoutWorker()
  if (!w) {
    const lo = eles.layout({ ...options, name: 'fcose' } as never)
    for (const type of ['layoutstart', 'layoutready', 'layoutstop']) {
      lo.on(type, () => this.emit(type))
    }
    this.inPage = lo
    lo.run()
    return this
  }
  const box = eles.boundingBox()
  const request = {
    kind: 'layout',
    elements: layoutPayload(eles, options),
    options: plainOptions(options),
    centre: { x: box.x1 + box.w / 2, y: box.y1 + box.h / 2 },
  }
  this.requestId = ask<LayoutRequest>(w, request as Omit<LayoutRequest, 'id'>, (reply) => {
    this.requestId = undefined
    if (this.stopped || options.cy.destroyed()) return
    if (!('positions' in reply)) {
      // The worker could not lay it out: lay it out here rather than leave the canvas held.
      const lo = eles.layout({ ...options, name: 'fcose' } as never)
      lo.one('layoutstop', () => this.emit('layoutstop'))
      this.inPage = lo
      lo.run()
      return
    }
    const positions = reply.positions
    // `false` leaves a node where it is, as the preset layout does; the typings allow positions only.
    const at = (n: NodeSingular) => {
      const p = positions[n.id()]
      return p ? { x: p.x, y: p.y } : false
    }
    countWorkerLayout(options.cy)
    eles.nodes().layoutPositions(this as never, { ...options, animate: false } as never, at as never)
  })
  return this
}

WorkerLayout.prototype.stop = function stop(this: WorkerLayoutThis) {
  this.stopped = true
  if (this.requestId !== undefined) {
    cancel(this.requestId)
    this.requestId = undefined
  }
  this.inPage?.stop()
  return this
}

;(cytoscape as unknown as (type: string, name: string, impl: unknown) => void)(
  'layout',
  WORKER_LAYOUT,
  WorkerLayout,
)

/** The layout name to run for `name`: fcose runs in the worker, every other layout as it is. */
export function runnableLayoutName(name: string): string {
  return name === 'fcose' ? WORKER_LAYOUT : name
}

/**
 * The bridge nodes of `core` (normalised undirected betweenness at least `threshold`, among the
 * nodes `eligible` selects), computed in the worker. Calls `done` with the ids, or with `null` when
 * the worker failed or was stopped. Returns `false` when there is no worker: compute it on the page.
 */
export function bridgeIdsOffThread(
  core: Core,
  eligible: string,
  threshold: number,
  done: (ids: string[] | null) => void,
): boolean {
  const w = layoutWorker()
  if (!w) return false
  const elements: ElementDefinition[] = []
  core.nodes().forEach((n) => {
    elements.push({ group: 'nodes', data: { id: n.id() } })
  })
  core.edges().forEach((e) => {
    elements.push({
      group: 'edges',
      data: { id: e.id(), source: e.source().id(), target: e.target().id() },
    })
  })
  const request = {
    kind: 'bridges',
    elements,
    eligible: core.nodes(eligible).map((n) => n.id()),
    threshold,
  }
  ask<BridgeRequest>(w, request as Omit<BridgeRequest, 'id'>, (reply) => {
    done('bridges' in reply ? reply.bridges : null)
  })
  return true
}
