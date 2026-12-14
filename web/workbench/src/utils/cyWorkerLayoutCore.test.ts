// @vitest-environment node
import { describe, expect, it } from 'vitest'
import { HIDDEN_CLASS, layoutPositions } from './cyWorkerLayoutCore'

describe('layoutPositions', () => {
  it('gives no position for a hidden node, so the page leaves it where it is', () => {
    // The recentring shift (the page's box centre less the copy's) was added to every node, hidden
    // ones too; fcose on the page moves no display:none node. The shift is non-zero when the page
    // measures a box the copy does not, labels for one (advisor, 7339fedb0).
    const node = (id: string, x: number, y: number, classes?: string) => ({
      group: 'nodes' as const,
      data: { id, w: 20, h: 20, pad: 0, bw: 0, rep: 4500 },
      position: { x, y },
      classes,
    })
    const out = layoutPositions({
      id: 1,
      kind: 'layout',
      elements: [
        node('a', 0, 0),
        node('b', 40, 25),
        node('h', 5, 7, HIDDEN_CLASS),
        { group: 'edges', data: { id: 'ab', source: 'a', target: 'b', len: 50, el: 0.45 } },
      ],
      options: { randomize: true, animate: false },
      centre: { x: 520, y: 312 },
    } as never)
    expect(Object.keys(out).sort()).toEqual(['a', 'b'])
  })
})
