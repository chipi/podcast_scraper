/**
 * A time limit on a full-redraw or Re-layout layout. A worker layout cannot be interrupted and
 * emits no `layoutstop` once stopped, so one that never answers left the canvas hidden behind
 * "Laying out graph…" for good (advisor, 08390e6cd). When the limit passes, the caller stops the
 * layout and finishes the pass with the positions as they are.
 *
 * The limit grows with the elements laid out. The one measured point: fcose held the page for
 * 20 s on the walk corpus's 2,334-node graph (S6, 2026-12-12); 30 ms an element gives that graph
 * several times that, and a small graph the 15 s floor. fcose's cost grows faster than linearly,
 * so a graph far larger than the walk corpus's can outrun the limit and be shown unlaid.
 */
export const layoutWatchdog = {
  ms(elements: number): number {
    return Math.max(15_000, 30 * elements)
  },
}

/**
 * Arms the limit for a layout of `elements` elements: after it, `expire` runs once, unless the
 * returned `settle` ran first. `settle` returns false when the limit already fired, so the caller's
 * `layoutstop` does not finish the pass twice.
 */
export function armLayoutWatchdog(elements: number, expire: (ms: number) => void): () => boolean {
  const ms = layoutWatchdog.ms(elements)
  let settled = false
  const timer = setTimeout(() => {
    if (settled) return
    settled = true
    expire(ms)
  }, ms)
  return () => {
    if (settled) return false
    settled = true
    clearTimeout(timer)
    return true
  }
}
