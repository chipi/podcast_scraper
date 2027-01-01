/**
 * How the kinds of things datasets state look: a colour, a shape and a size each, and an icon.
 * Nothing of it is written here. A module declares the look of its own types, with its icons,
 * in its part of the ontology; the platform keeps them in the database and gives them with the
 * types (`/api/knowledge/types`). A type that declares no look gets a spare colour and shows its
 * letter, as any other node type does.
 */
import type { KnowledgeIcon, KnowledgeLook } from '../api/knowledgeApi'

/** What tells the families apart without their colours: what happened, who, what and where. */
export type KindShape =
  | 'ellipse'
  | 'round-rectangle'
  | 'round-hexagon'
  | 'round-octagon'

export interface KindLook {
  /** The kind's name until the server's registry has answered. */
  label: string
  background: string
  border: string
  labelColor: string
  shape: KindShape
  /** Its height on the graph: what a story starts from is large, a detail of it small. */
  size: number
  /** For lists and panels: complete in itself, on any background. */
  icon?: string
  /** For the graph, which draws the shape and colour itself: the white lines alone. */
  glyph?: string
  /** Whose picture the icon is and under which licence. */
  credit?: string
}

const uri = (svg: string): string => `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`

/** The lines of an icon in white: alone, and on a tile of the kind's colour. */
function drawn(svg: string, background: string): { icon: string; glyph: string } {
  const lines = svg.slice(svg.indexOf('>', svg.indexOf('<svg')) + 1, svg.lastIndexOf('</svg>'))
  const open = (box: string) =>
    `<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="${box}" fill="none" ` +
    'stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
  const tile = `<rect x="-6" y="-6" width="36" height="36" rx="8" stroke="none" fill="${background}"/>`
  return {
    icon: uri(`${open('-6 -6 36 36')}${tile}${lines}</svg>`),
    glyph: uri(`${open('0 0 24 24')}${lines}</svg>`),
  }
}

/** An icon with holes or bare lines, on a white disc: it shows on any background. */
const onDisc = (svg: string, middle: number) =>
  uri(
    svg.replace(
      '<path',
      `<circle cx="${middle}" cy="${middle}" r="${middle * 0.97}" fill="#ffffff"/><path`,
    ),
  )

/** Where the platform gives the file of an icon that is complete in itself. */
export const iconAddress = (sha: string): string => `/api/knowledge/icons/${sha}`

/**
 * An icon as it is shown, by the form its module says it has: lines are drawn in white on the
 * kind's colour, a drawing with holes is laid on a white disc, and one that is complete in
 * itself is shown as it is.
 */
function shown(icon: KnowledgeIcon, background: string): { icon: string; glyph?: string } {
  if (icon.form === 'lines' && icon.svg) return drawn(icon.svg, background)
  if (icon.form === 'on_disc' && icon.svg) return { icon: onDisc(icon.svg, Number(icon.disc) || 12) }
  return { icon: icon.svg ? uri(icon.svg) : iconAddress(icon.sha) }
}

const SHAPES: readonly KindShape[] = ['ellipse', 'round-rectangle', 'round-hexagon', 'round-octagon']
const EVENT_SIZE = 44

/** A colour each for the kinds that declare no look: what a new module brings is told apart too. */
const SPARE: readonly (readonly [string, string])[] = [
  ['#3f6f9f', '#264463'],
  ['#8a5a2b', '#573818'],
  ['#5c7a34', '#394c20'],
  ['#8b4a6b', '#582e43'],
  ['#4b6a6a', '#2d4141'],
  ['#75559a', '#493561'],
]

/** The look of every kind that can be drawn, as the server has declared it. */
export const LOOKS: Record<string, KindLook> = {}

/** What the rest of the viewer reads of them (`graphTypeTraits.chrome`). */
export const CHROME: Record<
  string,
  { background: string; border: string; labelColor: string; legendLabel: string; icon?: string }
> = {}

/**
 * The looks by the beginning of an id, the longest beginning first: a source has types of its
 * own, finer than a kind, and its publisher has an icon for each.
 */
export const BY_ID: { prefix: string; icon: string; shape?: KindShape; credit?: string }[] = []

/** The icon of a thing: of what its id begins with when a module says so, else of its kind. */
export function iconOf(id: string, kind?: string): string | null {
  const by = BY_ID.find((b) => id.startsWith(b.prefix))
  if (by) return by.icon
  return (kind && LOOKS[kind]?.icon) || null
}

/** Whose picture the icon of a thing is, and under which licence, as its module says. */
export function iconCreditOf(id: string, kind?: string): string | null {
  const by = BY_ID.find((b) => id.startsWith(b.prefix))
  return (by ? by.credit : kind && LOOKS[kind]?.credit) || null
}

/**
 * Takes the looks the server declares: each kind's own where its module declares one, and a spare
 * colour where none does, the same one while the list is. What was learned before is forgotten.
 */
export function learnKinds(
  declared: readonly { name: string; label: string; event?: boolean; look?: KnowledgeLook | null }[],
  byId: readonly ({ id_prefix: string } & KnowledgeLook)[] = [],
): void {
  for (const kind of Object.keys(LOOKS)) delete LOOKS[kind]
  for (const kind of Object.keys(CHROME)) delete CHROME[kind]
  BY_ID.length = 0
  let spare = 0
  for (const k of [...declared].sort((a, b) => a.name.localeCompare(b.name))) {
    const own = k.look
    let look: KindLook
    if (own?.colour) {
      const shape = SHAPES.find((s) => s === own.shape) ?? 'round-rectangle'
      look = {
        label: k.label,
        background: own.colour,
        border: own.border ?? own.colour,
        labelColor: '#ffffff',
        shape,
        size: own.size ?? 30,
        ...(own.icon ? shown(own.icon, own.colour) : {}),
        credit: own.icon?.credit,
      }
    } else {
      const [background, border] = SPARE[spare++ % SPARE.length]!
      look = {
        label: k.label,
        background,
        border,
        labelColor: '#ffffff',
        shape: k.event ? 'round-octagon' : 'round-rectangle',
        size: k.event ? EVENT_SIZE : 30,
      }
    }
    LOOKS[k.name] = look
    CHROME[k.name] = {
      background: look.background,
      border: look.border,
      labelColor: look.labelColor,
      legendLabel: look.label,
      icon: look.icon,
    }
  }
  for (const b of byId) {
    // What the beginning is written into, a selector of the graph, takes no quote.
    if (!b.icon || /["\\]/.test(b.id_prefix)) continue
    BY_ID.push({
      prefix: b.id_prefix,
      icon: shown(b.icon, '#ffffff').icon,
      shape: SHAPES.find((s) => s === b.shape),
      credit: b.icon.credit,
    })
  }
  BY_ID.sort((a, b) => b.prefix.length - a.prefix.length || a.prefix.localeCompare(b.prefix))
}

/**
 * The layout of each link type, by its canvas name: long enough for its word between two icons.
 * Filled when the server's link types arrive, before anything of theirs is drawn.
 */
export const LINK_LAYOUT: Record<string, { length: number; elasticity: number }> = {}

/** Links the server makes from two datasets' equal numbers or names. Neither states them, and they
 * have no direction. */
export const HINTS: ReadonlySet<string> = new Set(['same_number', 'same_name'])

/** What a rule derives from what catalogues state. No source states it: its path is on the
 * event's page. */
export const DERIVED: ReadonlySet<string> = new Set(['potentially_affects'])
