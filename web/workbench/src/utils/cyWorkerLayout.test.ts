// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import cytoscape, { type Core, type ElementDefinition } from 'cytoscape'
import { answer, HIDDEN_CLASS, type WorkerRequest } from './cyWorkerLayoutCore'

/**
 * The graph's fcose layout in a worker (S6, 2026-12-12). The worker is a fake that answers through
 * the same `answer` the real one runs, a task later, as a worker's message would arrive.
 */
class FakeWorker {
  static made: FakeWorker[] = []
  requests: WorkerRequest[] = []
  terminated = false
  reply: (request: WorkerRequest) => unknown = answer
  onmessage: ((event: { data: unknown }) => void) | null = null
  onerror: (() => void) | null = null
  constructor() {
    FakeWorker.made.push(this)
  }
  postMessage(request: WorkerRequest): void {
    this.requests.push(request)
    setTimeout(() => {
      // A worker receives a structured clone, never the page's objects.
      if (!this.terminated) this.onmessage?.({ data: this.reply(structuredClone(request)) })
    }, 0)
  }
  terminate(): void {
    this.terminated = true
  }
}

async function freshModule() {
  vi.resetModules()
  return import('./cyWorkerLayout')
}

function graph(): Core {
  const elements: ElementDefinition[] = [
    { data: { id: 'tc:a', type: 'TopicCluster' } },
    { data: { id: 't1', type: 'Topic', parent: 'tc:a' } },
    { data: { id: 't2', type: 'Topic', parent: 'tc:a' } },
    { data: { id: 'p1', type: 'Entity_person' } },
    { data: { id: 'p2', type: 'Entity_person' } },
    { data: { id: 'e1', type: 'Episode' } },
    { data: { id: 'hidden', type: 'Insight' } },
    { data: { id: 'x1', source: 't1', target: 'p1' } },
    { data: { id: 'x2', source: 't2', target: 'p1' } },
    { data: { id: 'x3', source: 'p1', target: 'e1' } },
    { data: { id: 'x4', source: 'e1', target: 'p2' } },
    { data: { id: 'x5', source: 'p2', target: 'hidden' } },
  ]
  const cy = cytoscape({ headless: true, styleEnabled: true, elements })
  cy.nodes().style({ width: 20, height: 20 })
  cy.$id('hidden').style('display', 'none')
  return cy
}

function stops(layout: { on: (ev: string, fn: () => void) => void }): { count: number; done: Promise<void> } {
  const seen = { count: 0, done: Promise.resolve() }
  seen.done = new Promise((resolve) =>
    layout.on('layoutstop', () => {
      seen.count += 1
      resolve()
    }),
  )
  return seen
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 20))

describe('fcose-worker (S6)', () => {
  beforeEach(() => {
    FakeWorker.made = []
    vi.stubGlobal('Worker', FakeWorker)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('lays the whole graph out in the worker and emits one layoutstop with every node placed', async () => {
    const { WORKER_LAYOUT } = await freshModule()
    const { giKgCoseLayoutOptionsMain } = await import('./cyCoseLayoutOptions')
    const cy = graph()
    const layout = cy.elements().layout({ ...giKgCoseLayoutOptionsMain(), name: WORKER_LAYOUT } as never)
    const seen = stops(layout as never)
    layout.run()
    await seen.done
    await tick()

    expect(FakeWorker.made).toHaveLength(1)
    expect(FakeWorker.made[0]!.requests.map((r) => r.kind)).toEqual(['layout'])
    expect(seen.count).toBe(1)
    const xs = cy.nodes(':childless').map((n) => n.position('x'))
    expect(xs.every(Number.isFinite)).toBe(true)
    expect(new Set(xs.map((x) => Math.round(x))).size).toBeGreaterThan(1)
  })

  it('sends each element its own repulsion, length and elasticity, evaluated on the page', async () => {
    const { WORKER_LAYOUT } = await freshModule()
    const cy = graph()
    cy.elements()
      .layout({
        name: WORKER_LAYOUT,
        nodeRepulsion: (n: cytoscape.NodeSingular) => (n.id() === 'p1' ? 111 : 222),
        idealEdgeLength: (e: cytoscape.EdgeSingular) => (e.id() === 'x3' ? 333 : 50),
        edgeElasticity: () => 0.7,
        randomize: true,
      } as never)
      .run()
    const sent = FakeWorker.made[0]!.requests[0]!.elements
    const data = (id: string) => sent.find((e) => e.data.id === id)!
    expect(data('p1').data.rep).toBe(111)
    expect(data('p2').data.rep).toBe(222)
    expect(data('x3').data.len).toBe(333)
    expect(data('x1').data.el).toBe(0.7)
    expect(data('t1').data.parent).toBe('tc:a')
    expect(data('hidden').classes).toBe(HIDDEN_CLASS)
    expect(data('p1').classes).toBeUndefined()
    expect(JSON.stringify(FakeWorker.made[0]!.requests[0]!.options)).not.toContain('nodeRepulsion')
    await tick()
  })

  it('a stopped layout moves nothing, emits no layoutstop and ends the worker', async () => {
    const { WORKER_LAYOUT } = await freshModule()
    const cy = graph()
    cy.nodes().positions(() => ({ x: 5, y: 5 }))
    const layout = cy.elements().layout({ name: WORKER_LAYOUT, randomize: true } as never)
    const seen = stops(layout as never)
    layout.run()
    layout.stop()
    await tick()

    expect(seen.count).toBe(0)
    expect(cy.nodes(':childless').every((n) => n.position('x') === 5)).toBe(true)
    expect(FakeWorker.made[0]!.terminated).toBe(true)
  })

  it('leaves a hidden node where it is, as fcose on the page does', async () => {
    // The recentring shift was added to every node, hidden ones too: fcose on the page lays out
    // and moves no display:none node (advisor, 7339fedb0).
    const { WORKER_LAYOUT } = await freshModule()
    const cy = graph()
    cy.nodes().positions((_n: unknown, i: number) => ({ x: 1000 + i * 40, y: 900 + i * 25 }))
    cy.$id('hidden').position({ x: 5, y: 7 })
    const layout = cy.elements().layout({ name: WORKER_LAYOUT, randomize: true } as never)
    const seen = stops(layout as never)
    layout.run()
    await seen.done
    expect(cy.$id('hidden').position()).toEqual({ x: 5, y: 7 })
    expect(cy.$id('p1').position('x')).not.toBe(1000 + 3 * 40)
  })

  it('stopping one layout leaves the others in flight in a worker, and a bridge request answered', async () => {
    // Stopping a layout ended the shared worker and errored every request waiting on it: another
    // layout then ran fcose on the page and a bridge request was dropped (advisor, 08390e6cd).
    const { WORKER_LAYOUT, bridgeIdsOffThread } = await freshModule()
    const cy = graph()
    const first = cy.elements().layout({ name: WORKER_LAYOUT, randomize: true } as never)
    const second = cy.elements().layout({ name: WORKER_LAYOUT, randomize: true } as never)
    const seen = stops(second as never)
    first.run()
    second.run()
    let bridges: string[] | null | undefined
    bridgeIdsOffThread(cy, 'node', 0, (ids) => (bridges = ids))
    first.stop()
    await seen.done
    await tick()

    expect(seen.count).toBe(1)
    expect(FakeWorker.made[0]!.terminated).toBe(true)
    expect(FakeWorker.made).toHaveLength(2)
    expect(FakeWorker.made[1]!.requests.map((r) => r.kind)).toEqual(['layout', 'bridges'])
    expect(Array.isArray(bridges)).toBe(true)
  })

  it('a worker failing still errors every request waiting on it', async () => {
    const { WORKER_LAYOUT } = await freshModule()
    const cy = graph()
    const layout = cy.elements().layout({ name: WORKER_LAYOUT, randomize: true } as never)
    const seen = stops(layout as never)
    layout.run()
    FakeWorker.made[0]!.terminated = true
    FakeWorker.made[0]!.onerror?.()
    await seen.done
    expect(seen.count).toBe(1)
    expect(FakeWorker.made).toHaveLength(1)
  })

  it('lays part of the graph out in the worker, placing it as fcose places it on the page', async () => {
    // Expand's append and the :visible re-layout lay out part of the graph, and ran fcose on the
    // page (S7, 2026-12-13). fcose drops an edge reaching outside its collection and lays a node
    // whose parent is outside as top-level, so the worker's copy holds neither.
    const seeded = () => {
      const cy = graph()
      cy.nodes().positions((_n: unknown, i: number) => ({ x: (i * 37) % 100, y: (i * 53) % 100 }))
      return cy
    }
    const part = (cy: Core) => cy.$('#t1, #p1, #e1, #x1, #x3, #x4')
    // fcose: randomize false needs quality 'proof' (its README); that pair starts from the positions.
    const opts = { randomize: false, quality: 'proof', animate: false, fit: false }
    const at = (cy: Core) =>
      Object.fromEntries(
        cy.nodes(':childless').map((n) => [n.id(), [Math.round(n.position('x')), Math.round(n.position('y'))]]),
      )
    const place = async (cy: Core, name: string) => {
      const layout = part(cy).layout({ ...opts, name } as never)
      const seen = stops(layout as never)
      layout.run()
      await seen.done
      return at(cy)
    }
    vi.stubGlobal('Worker', undefined)
    const onPage = await place(seeded(), (await freshModule()).WORKER_LAYOUT)
    vi.stubGlobal('Worker', FakeWorker)
    const before = at(seeded())
    const inWorker = await place(seeded(), (await freshModule()).WORKER_LAYOUT)

    expect(FakeWorker.made).toHaveLength(1)
    const sent = FakeWorker.made[0]!.requests[0]!.elements.map((e) => e.data.id)
    expect(sent.sort()).toEqual(['e1', 'p1', 't1', 'x1', 'x3'].sort())
    expect(FakeWorker.made[0]!.requests[0]!.elements.find((e) => e.data.id === 't1')!.data.parent).toBeUndefined()
    expect(inWorker).toEqual(onPage)
    for (const id of ['t2', 'p2']) expect(inWorker[id]).toEqual(before[id])
    expect(inWorker.p1).not.toEqual(before.p1)
  })

  it('with fixed nodes, places the rest as fcose does on the page and moves no fixed node', async () => {
    // An expand lays out only the appended nodes, the nodes they touch held where they are drawn
    // (S7, 2026-12-13). fcose does not recentre when a node is fixed, so neither may the worker.
    const seeded = () => {
      const cy = graph()
      cy.nodes().positions((_n: unknown, i: number) => ({ x: (i * 37) % 100, y: (i * 53) % 100 }))
      return cy
    }
    const at = (cy: Core) =>
      Object.fromEntries(
        cy.nodes(':childless').map((n) => [n.id(), [Math.round(n.position('x')), Math.round(n.position('y'))]]),
      )
    const place = async (cy: Core, name: string) => {
      const p1 = cy.$id('p1').position()
      const layout = cy.$('#t1, #p1, #e1, #x1, #x3, #x4').layout({
        randomize: false,
        animate: false,
        fit: false,
        fixedNodeConstraint: [{ nodeId: 'p1', position: { x: p1.x, y: p1.y } }],
        name,
      } as never)
      const seen = stops(layout as never)
      layout.run()
      await seen.done
      return at(cy)
    }
    vi.stubGlobal('Worker', undefined)
    const onPage = await place(seeded(), (await freshModule()).WORKER_LAYOUT)
    vi.stubGlobal('Worker', FakeWorker)
    const before = at(seeded())
    const inWorker = await place(seeded(), (await freshModule()).WORKER_LAYOUT)

    expect(FakeWorker.made).toHaveLength(1)
    expect(inWorker).toEqual(onPage)
    expect(inWorker.p1).toEqual(before.p1)
    expect(inWorker.e1).not.toEqual(before.e1)
  })

  it('without a Worker, fcose runs on the page and still emits layoutstop', async () => {
    vi.stubGlobal('Worker', undefined)
    const { WORKER_LAYOUT } = await freshModule()
    const cy = graph()
    const layout = cy.elements().layout({ name: WORKER_LAYOUT, randomize: true } as never)
    const seen = stops(layout as never)
    layout.run()
    await seen.done

    expect(seen.count).toBeGreaterThan(0)
  })

  it('a worker that fails lays the graph out on the page instead of leaving it held', async () => {
    const { WORKER_LAYOUT } = await freshModule()
    const cy = graph()
    const layout = cy.elements().layout({ name: WORKER_LAYOUT, randomize: true } as never)
    const seen = stops(layout as never)
    layout.run()
    FakeWorker.made[0]!.reply = (r) => ({ id: r.id, error: 'boom' })
    await seen.done

    expect(seen.count).toBeGreaterThan(0)
  })

  it('names the same bridges in the worker as on the page', async () => {
    const { bridgeIdsOffThread } = await freshModule()
    const cy = graph()
    const eligible = '[type = "Topic"], [type = "Entity_person"]'
    const bc = cy.elements().betweennessCentrality({ directed: false })
    const onPage = cy
      .nodes(eligible)
      .filter((n) => bc.betweennessNormalized(n) >= 0.05)
      .map((n) => n.id())
      .sort()

    const got = await new Promise<string[] | null>((resolve) => {
      expect(bridgeIdsOffThread(cy, eligible, 0.05, resolve)).toBe(true)
    })

    expect(onPage.length).toBeGreaterThan(0)
    expect(got?.slice().sort()).toEqual(onPage)
  })

  it('runs fcose in the worker for fcose, and every other layout as it is', async () => {
    const { runnableLayoutName, WORKER_LAYOUT } = await freshModule()
    expect(runnableLayoutName('fcose')).toBe(WORKER_LAYOUT)
    expect(runnableLayoutName('timeline')).toBe('timeline')
    expect(runnableLayoutName('preset')).toBe('preset')
  })
})
