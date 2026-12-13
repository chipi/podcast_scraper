import cytoscape, { type ElementDefinition } from 'cytoscape'
import { describe, expect, it } from 'vitest'

import { SELECTION_DIM_TRANSITION_MAX_NODES } from './cyGraphStylesheet'
import { watchSelectionDimTransition } from './cySelectionDimTransition'

const nodes = (n: number, from = 0): ElementDefinition[] =>
  Array.from({ length: n }, (_, i) => ({ group: 'nodes', data: { id: `n${from + i}` } }))

const settle = () => new Promise<void>((r) => queueMicrotask(r))

describe('watchSelectionDimTransition', () => {
  it('restyles once when an expand takes the graph over the limit, and once when it comes back', async () => {
    // The stylesheet decides the transition from the node count at the graph's build; an expand
    // that adds nodes kept the 150 ms fade on a graph past the limit (S7, 2026-12-13).
    const limit = SELECTION_DIM_TRANSITION_MAX_NODES
    const cy = cytoscape({ headless: true, elements: nodes(limit - 10) })
    const restyled: number[] = []
    const stop = watchSelectionDimTransition(cy, (count) => restyled.push(count))
    cy.add(nodes(5, limit))
    await settle()
    expect(restyled).toEqual([])
    cy.add(nodes(20, limit + 100))
    cy.add(nodes(20, limit + 200))
    await settle()
    expect(restyled).toEqual([limit + 35])
    cy.add(nodes(10, limit + 300))
    await settle()
    expect(restyled).toEqual([limit + 35])
    cy.remove(cy.nodes().slice(0, 100))
    await settle()
    expect(restyled).toEqual([limit + 35, limit - 55])
    stop()
    cy.add(nodes(200, limit + 400))
    await settle()
    expect(restyled).toHaveLength(2)
    cy.destroy()
  })
})
