/**
 * A plain map drawn here, with no map service: longitude and latitude are the two axes (an
 * equirectangular map), so a point's place on it is its coordinates and nothing is asked of
 * anybody. Areas near the poles look wider than they are; distances are never read off the map.
 */

/** A point as maps write it: longitude first. */
export type LonLat = [number, number]

export const WIDTH = 360
export const HEIGHT = 180
const EARTH_KM = 6371.0088
const RAD = Math.PI / 180

/** Where a point of the globe is on the map. */
export function project(lon: number, lat: number): { x: number; y: number } {
  return { x: lon + 180, y: 90 - lat }
}

/**
 * The path of a line through points. Where it crosses the line at which east meets west it is
 * broken there, so that it does not run across the whole map.
 */
export function pathOf(points: LonLat[], close = false): string {
  let out = ''
  let before: number | null = null
  let broken = false
  for (const [lon, lat] of points) {
    const { x, y } = project(lon, lat)
    const jump = before !== null && Math.abs(lon - before) > 180
    broken = broken || jump
    out += `${before === null || jump ? 'M' : 'L'}${x.toFixed(2)} ${y.toFixed(2)}`
    before = lon
  }
  return close && !broken && out ? `${out}Z` : out
}

/** The points of a circle on the globe, a given number of kilometres around a place. */
export function circle(lat: number, lon: number, km: number, steps = 72): LonLat[] {
  const far = km / EARTH_KM
  const lat1 = lat * RAD
  const out: LonLat[] = []
  for (let i = 0; i <= steps; i++) {
    const bearing = (i / steps) * 2 * Math.PI
    const lat2 = Math.asin(Math.sin(lat1) * Math.cos(far) + Math.cos(lat1) * Math.sin(far) * Math.cos(bearing))
    const turned = Math.atan2(
      Math.sin(bearing) * Math.sin(far) * Math.cos(lat1),
      Math.cos(far) - Math.sin(lat1) * Math.sin(lat2),
    )
    const lon2 = ((lon + turned / RAD + 540) % 360) - 180
    out.push([lon2, lat2 / RAD])
  }
  return out
}

/** The path of a country's outline: polygons of rings, the first ring the outer edge. */
export function outlinePath(polygons: LonLat[][][]): string {
  return polygons.map((polygon) => polygon.map((ring) => pathOf(ring, true)).join('')).join('')
}

/** A part of the map that is looked at. */
export interface View {
  x: number
  y: number
  w: number
  h: number
}

/** The whole map without the far south, where nothing of ours is. */
export const WHOLE: View = { x: 0, y: 0, w: WIDTH, h: 150 }

/** The view, nearer or farther by a factor, with the point (px, py) of the map staying put. */
export function zoomed(view: View, factor: number, px: number, py: number): View {
  const w = Math.min(WIDTH, Math.max(4, view.w * factor))
  const h = (w * view.h) / view.w
  const x = px - ((px - view.x) * w) / view.w
  const y = py - ((py - view.y) * h) / view.h
  return clamped({ x, y, w, h })
}

/** The view kept on the map. */
export function clamped(view: View): View {
  const w = Math.min(view.w, WIDTH)
  const h = Math.min(view.h, HEIGHT)
  return { w, h, x: Math.min(Math.max(view.x, 0), WIDTH - w), y: Math.min(Math.max(view.y, 0), HEIGHT - h) }
}

/** A view that holds the given points with room around them, in the shape of the map's frame. */
export function around(points: LonLat[], frame: View = WHOLE): View {
  if (!points.length) return frame
  const xs = points.map(([lon]) => lon + 180)
  const ys = points.map(([, lat]) => 90 - lat)
  const wide = Math.max(...xs) - Math.min(...xs)
  const high = Math.max(...ys) - Math.min(...ys)
  const ratio = frame.w / frame.h
  const w = Math.min(WIDTH, Math.max(wide * 1.4, high * 1.4 * ratio, 12))
  const h = w / ratio
  return clamped({ x: (Math.max(...xs) + Math.min(...xs)) / 2 - w / 2, y: (Math.max(...ys) + Math.min(...ys)) / 2 - h / 2, w, h })
}
