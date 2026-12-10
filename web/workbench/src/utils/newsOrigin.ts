/**
 * What a news row names as an item's origin (batch 3 item 6, D2 a): its publisher, else its site,
 * then "via <aggregator>" when it came via one. An unregistered site's story via an aggregator has
 * the aggregator as its publisher (item 17), so it names the site: "<site> · via <aggregator>".
 */
export interface NewsOriginSource {
  publisher?: { id: string; name: string } | null
  via?: { id: string; name: string } | null
  site?: string | null
}

export interface NewsOrigin {
  /** The publisher's or the site's name. */
  name: string
  /** True when `name` is the publisher's (it can open the publisher's page). */
  isPublisher: boolean
  /** The aggregator's name, or '' when the item did not come via one. */
  via: string
}

export function newsOrigin(item: NewsOriginSource): NewsOrigin {
  const via = item.via?.name ?? ''
  const siteViaAggregator = !!item.via && item.publisher?.id === item.via.id && !!item.site
  if (item.publisher && !siteViaAggregator) {
    return { name: item.publisher.name, isPublisher: true, via }
  }
  return { name: item.site ?? item.publisher?.name ?? '', isPublisher: false, via }
}

/** The origin as one line of text: "<name>" or "<name> · via <aggregator>". */
export function newsOriginLine(item: NewsOriginSource): string {
  const o = newsOrigin(item)
  return o.via && o.name ? `${o.name} · via ${o.via}` : o.name
}
