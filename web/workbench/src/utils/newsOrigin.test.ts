import { describe, expect, it } from 'vitest'

import { newsOrigin, newsOriginLine } from './newsOrigin'

const HN = { id: 'org:hacker-news', name: 'Hacker News' }
const WIRE = { id: 'org:other-wire', name: 'Other Wire' }

describe('newsOrigin (batch 3 item 6, D2 a)', () => {
  it("names a site's own story by its publisher, with no via", () => {
    expect(newsOriginLine({ publisher: WIRE, via: null, site: 'otherwire.test' })).toBe('Other Wire')
    expect(newsOrigin({ publisher: WIRE, site: 'otherwire.test' }).isPublisher).toBe(true)
  })

  it("names a registered site's story via an aggregator by both", () => {
    const o = newsOrigin({ publisher: WIRE, via: HN, site: 'otherwire.test' })
    expect(o).toEqual({ name: 'Other Wire', isPublisher: true, via: 'Hacker News' })
    expect(newsOriginLine({ publisher: WIRE, via: HN, site: 'otherwire.test' })).toBe(
      'Other Wire · via Hacker News',
    )
  })

  it("names an unregistered site's story by the site, via the aggregator", () => {
    const o = newsOrigin({ publisher: HN, via: HN, site: 'nowhere.test' })
    expect(o).toEqual({ name: 'nowhere.test', isPublisher: false, via: 'Hacker News' })
    expect(newsOriginLine({ publisher: HN, via: HN, site: 'nowhere.test' })).toBe(
      'nowhere.test · via Hacker News',
    )
  })

  it('names the site when there is no publisher at all', () => {
    expect(newsOriginLine({ publisher: null, site: 'nowhere.test' })).toBe('nowhere.test')
  })
})
