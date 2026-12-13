// @vitest-environment node
import { describe, expect, it } from 'vitest'
import cytoscape from 'cytoscape'
import fcose from 'cytoscape-fcose'
import { appendedLayout } from './graphAppendLayout'

cytoscape.use(fcose)

/**
 * An expand's append was never laid out: each new node sat on a 40 px ring around one neighbour,
 * or at (0,0) (S7, 2026-12-13). Now only the appended nodes are laid out, every drawn node they
 * touch held where it is.
 */
describe('appendedLayout', () => {
  function drawn() {
    const cy = cytoscape({
      headless: true,
      styleEnabled: true,
      // Without it cytoscape's default layout puts every node at (0,0), whatever is given.
      layout: { name: 'preset' },
      elements: [
        { data: { id: 'a' }, position: { x: 0, y: 0 } },
        { data: { id: 'b' }, position: { x: 200, y: 0 } },
        { data: { id: 'far' }, position: { x: 900, y: 900 } },
        { data: { id: 'ab', source: 'a', target: 'b' } },
      ],
    })
    cy.nodes().style({ width: 20, height: 20 })
    return cy
  }

  it('moves only the appended nodes, the drawn ones they touch fixed', async () => {
    const cy = drawn()
    cy.add([
      { data: { id: 'n1' }, position: { x: 1, y: 1 } },
      { data: { id: 'n2' }, position: { x: 1, y: 1 } },
      { data: { id: 'n3' }, position: { x: 1, y: 1 } },
      { data: { id: 'a1', source: 'a', target: 'n1' } },
      { data: { id: 'a2', source: 'a', target: 'n2' } },
      { data: { id: 'b3', source: 'b', target: 'n3' } },
    ])
    cy.nodes().style({ width: 20, height: 20 })
    const layout = appendedLayout(cy, cy.$('#n1, #n2, #n3'), { name: 'fcose', animate: false })
    expect(layout).not.toBeNull()
    await new Promise<void>((resolve) => {
      layout!.one('layoutstop', () => resolve())
      layout!.run()
    })

    expect(cy.$id('a').position().x).toBeCloseTo(0, 6)
    expect(cy.$id('a').position().y).toBeCloseTo(0, 6)
    expect(cy.$id('b').position().x).toBeCloseTo(200, 6)
    expect(cy.$id('b').position().y).toBeCloseTo(0, 6)
    expect(cy.$id('far').position()).toEqual({ x: 900, y: 900 })
    const p = (id: string) => cy.$id(id).position()
    const apart = (u: string, v: string) => Math.hypot(p(u).x - p(v).x, p(u).y - p(v).y)
    expect(apart('n1', 'n2')).toBeGreaterThan(10)
    expect(apart('n1', 'a')).toBeGreaterThan(10)
    expect(apart('n3', 'b')).toBeLessThan(apart('n3', 'a'))
  })

  it('leaves out the edges it is told to, and the drawn nodes only they reach', async () => {
    const cy = drawn()
    cy.add([
      { data: { id: 'ins' }, position: { x: 1, y: 1 } },
      { data: { id: 'toA', source: 'ins', target: 'a' } },
      { data: { id: 'toFar', source: 'ins', target: 'far' } },
    ])
    cy.nodes().style({ width: 20, height: 20 })
    const layout = appendedLayout(cy, cy.$('#ins'), { name: 'fcose', animate: false }, cy.$('#toFar'))
    expect(layout).not.toBeNull()
    const eles = (layout as unknown as { options: { eles: cytoscape.Collection } }).options.eles
    expect(eles.map((e) => e.id()).sort()).toEqual(['a', 'ins', 'toA'])
  })

  it('has nothing to lay out without appended nodes', () => {
    expect(appendedLayout(drawn(), cytoscape({ headless: true }).collection(), { name: 'fcose' })).toBeNull()
  })
})
