import { describe, expect, it } from 'vitest'

import { around, circle, clamped, outlinePath, pathOf, project, WHOLE, zoomed } from './mapGeometry'

describe('mapGeometry', () => {
  it('puts a point at its longitude and latitude', () => {
    expect(project(0, 0)).toEqual({ x: 180, y: 90 })
    expect(project(-180, 90)).toEqual({ x: 0, y: 0 })
    expect(project(4.9, 52.37)).toEqual({ x: 184.9, y: 37.63 })
  })

  it('draws a circle of so many kilometres on the globe, not on the map', () => {
    // On the equator a degree is 111.195 km in every direction.
    const here = circle(0, 0, 111.195, 4)
    // (A zero may come out signed; it is the same place.)
    expect(here.map(([lon, lat]) => [Number(lon.toFixed(3)) || 0, Number(lat.toFixed(3)) || 0])).toEqual([
      [0, 1],
      [1, 0],
      [0, -1],
      [-1, 0],
      [0, 1],
    ])
    // Far north the same distance spans more degrees of longitude, and none more of latitude.
    const north = circle(60, 10, 300, 4)
    expect(north[0][1]).toBeCloseTo(60 + 300 / 111.195, 2)
    expect(north[1][0] - 10).toBeCloseTo(5.39, 1)
  })

  it('breaks a line where east meets west instead of running across the map', () => {
    const fiji = circle(-17.7, 179.5, 300, 36)
    const path = pathOf(fiji, true)
    expect(path.match(/M/g)?.length).toBe(3)
    expect(path.endsWith('Z')).toBe(false)
    // A line that does not cross is one piece, closed.
    expect(pathOf(circle(52, 5, 300, 36), true)).toMatch(/^M[^M]+Z$/)
    expect(pathOf([])).toBe('')
  })

  it('draws an outline as its rings', () => {
    const square = [
      [
        [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 1],
        ],
      ],
    ] as [number, number][][][]
    expect(outlinePath(square)).toBe('M180.00 90.00L181.00 90.00L181.00 89.00L180.00 89.00Z')
  })

  it('zooms on a point, stays on the map, and frames what is given', () => {
    const near = zoomed(WHOLE, 0.5, 184.9, 37.63)
    expect(near.w).toBe(180)
    // The point under the cursor stays where it was in the frame.
    expect((184.9 - near.x) / near.w).toBeCloseTo((184.9 - WHOLE.x) / WHOLE.w, 6)
    expect(zoomed(WHOLE, 4, 10, 10).w).toBe(360)
    expect(zoomed(WHOLE, 0.0001, 10, 10).w).toBe(4)
    expect(clamped({ x: -50, y: 170, w: 100, h: 50 })).toEqual({ x: 0, y: 130, w: 100, h: 50 })
    const two = around([
      [43.38, 38.49],
      [44.95, 38.55],
    ])
    expect(two.w).toBe(12)
    expect(two.x + two.w / 2).toBeCloseTo(180 + (43.38 + 44.95) / 2, 6)
    expect(around([])).toEqual(WHOLE)
  })
})
