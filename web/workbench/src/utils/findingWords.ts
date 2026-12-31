import type { Finding, FindingLevel } from '../api/assetsApi'

/** A level of a finding, as part of a sentence about one asset. */
export const LEVEL_WORDS: Record<FindingLevel, string> = {
  affected_by_version: 'affected by version',
  version_unknown: 'no version recorded, so it may be affected',
  versions_not_stated: 'the source states no versions',
  check_by_hand: 'compare the version by hand',
  near_stated_point: 'near the point its source gives',
  point_in_area: 'the point its source gives lies inside it',
  in_named_country: 'in a country its source names',
}

/** Whether a finding is of an area, a whole country, and not of a place at a point. */
export function ofArea(f: Finding): boolean {
  return f.country_named !== null && f.watch_km === null
}

/**
 * How a place or an area stands to an event, the stated and the worked out kept apart: what the
 * event's source says of the country, and what is worked out here from a point.
 */
export function reach(f: Finding, whose: 'your place' | 'the place'): string {
  if (ofArea(f)) {
    const named = f.country_named ? 'Its source names the country.' : 'Its source names no country.'
    if (f.inside_outline === null) return named
    const side = f.inside_outline ? 'inside' : 'outside'
    return `The point its source gives lies ${side} the outline of the country (worked out here, by a coarse outline). ${named}`
  }
  const named = f.country_named
    ? `Its source names the country of ${whose}.`
    : `Its source does not name the country of ${whose}.`
  if (f.distance_km === null) return named
  return `About ${f.distance_km} km from the point its source gives (${f.worked_out}, worked out here). ${named}`
}
