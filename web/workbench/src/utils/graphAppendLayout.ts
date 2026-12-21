import type { Collection, Core, EdgeCollection, Layouts } from 'cytoscape'

/**
 * The layout of what an expand just appended (`fresh`): the fresh nodes, the drawn nodes they touch
 * and the edges among them, each drawn node fixed where it is (fcose `fixedNodeConstraint`), so the
 * graph already on screen keeps its shape (S7, 2026-12-13). It starts from where the nodes are
 * (`randomize: false`): the append seeds each fresh node beside a drawn neighbour. With the
 * worker's layout name it runs in the worker. `null` when there is nothing fresh. Edges in
 * `leaveOut` take no part, nor do the nodes only they would bring in (an Insight's edges to topics).
 */
export function appendedLayout(
  core: Core,
  fresh: Collection,
  options: Record<string, unknown>,
  leaveOut?: Collection,
): Layouts | null {
  const freshNodes = fresh.nodes()
  if (freshNodes.empty()) return null
  const usable = (edges: EdgeCollection): EdgeCollection => (leaveOut ? edges.difference(leaveOut) : edges)
  const nodes = freshNodes.union(usable(freshNodes.connectedEdges()).connectedNodes())
  const inside = new Set(nodes.map((n) => n.id()))
  const edges = usable(nodes.connectedEdges()).filter((e) => inside.has(e.source().id()) && inside.has(e.target().id()))
  const fixedNodeConstraint = nodes.difference(freshNodes).nodes().map((n) => {
    const p = n.position()
    return { nodeId: n.id(), position: { x: p.x, y: p.y } }
  })
  return core.collection().union(nodes).union(edges).layout({
    ...options,
    randomize: false,
    fit: false,
    animate: false,
    fixedNodeConstraint,
  } as never)
}
