/**
 * What a source says of an entity or of a relationship, shown by what its type declares: the
 * words for a property and the kind of its value come from the ontology, so that no list of a
 * module's properties stands in this viewer.
 */
import { web } from '../utils/webLink'

/** A property as the ontology declares it for a type. */
export interface KnowledgeProperty {
  name: string
  label: string
  /** text, day, number, yes_no, list, link, links; and point, proof, ranges, groups, which have their own way of being shown. */
  kind: string
  definition: string
}

export interface ShownProperty {
  name: string
  label: string
  text: string
  /** For a link or links: each with the place it leads to as its words. */
  links: { href: string; text: string }[]
}

function host(href: string): string {
  try {
    return new URL(href).hostname.replace(/^www\./, '')
  } catch {
    return href
  }
}

function linked(value: unknown): { href: string; text: string }[] {
  const all = Array.isArray(value) ? value : [value]
  return all
    .map((v) => web(typeof v === 'string' ? v : ''))
    .filter((href): href is string => Boolean(href))
    .map((href) => ({ href, text: host(href) }))
}

/** How many values of a list are written out: a source may list two thousand versions. */
export const MOST_LISTED = 12

function listed(value: unknown): string {
  if (!Array.isArray(value)) return String(value)
  const shown = value.slice(0, MOST_LISTED).map(String).join(', ')
  return value.length > MOST_LISTED ? `${shown}, and ${value.length - MOST_LISTED} more` : shown
}

/** Whether two shown properties say the same: the same words and the same places. */
export function sameShown(a: ShownProperty, b: ShownProperty): boolean {
  return (
    a.name === b.name &&
    a.text === b.text &&
    a.links.length === b.links.length &&
    a.links.every((l, i) => l.href === b.links[i]!.href)
  )
}

/**
 * The declared properties that `props` holds a value for, in the order they are declared, each as
 * it is shown. `without` names those the caller shows in a place of their own. A property that
 * no type declares is not shown: the platform keeps it and counts it at the load.
 */
export function shownProperties(
  declared: readonly KnowledgeProperty[],
  props: Record<string, unknown>,
  without: readonly string[] = [],
): ShownProperty[] {
  const out: ShownProperty[] = []
  for (const p of declared) {
    const value = props[p.name]
    if (without.includes(p.name) || value === undefined || value === null || value === '') continue
    let text = ''
    let links: { href: string; text: string }[] = []
    if (p.kind === 'link' || p.kind === 'links') links = linked(value)
    else if (p.kind === 'list') text = listed(value)
    else if (p.kind === 'day') text = String(value).slice(0, 10)
    else if (p.kind === 'yes_no') text = value === true ? 'yes' : value === false ? 'no' : String(value)
    else if (p.kind === 'text' || p.kind === 'number') text = typeof value === 'object' ? '' : String(value)
    if (text || links.length) out.push({ name: p.name, label: p.label, text, links })
  }
  return out
}
