/**
 * How the kinds of things datasets state look: a colour, a shape and a size each, and an icon.
 * What comes from STIX has the icon OASIS shows for its STIX type and no other
 * (`assets/stix/LICENSE.md`); a type MITRE adds has MITRE's own, or else one made for that type
 * (`assets/mitre/LICENSE.md`). Only a kind STIX does not know has one of Tabler's
 * (`assets/tabler/LICENSE.md`). A kind a module declares and this file does not name shows its
 * letter, as any other node type does.
 */
import analytic from '../assets/mitre/x-mitre-analytic.svg?raw'
import asset from '../assets/mitre/x-mitre-asset.svg?raw'
import dataComponent from '../assets/mitre/x-mitre-data-component.svg?raw'
import dataSource from '../assets/mitre/x-mitre-data-source.svg?raw'
import detectionStrategy from '../assets/mitre/x-mitre-detection-strategy.svg?raw'
import tactic from '../assets/mitre/x-mitre-tactic.png'
import attackPattern from '../assets/stix/attack-pattern.png'
import campaign from '../assets/stix/campaign.png'
import coa from '../assets/stix/coa.png'
import customObject from '../assets/stix/custom-object.svg?raw'
import domainName from '../assets/stix/domain-name.png'
import file from '../assets/stix/file.png'
import grouping from '../assets/stix/grouping.png'
import identity from '../assets/stix/identity.png'
import indicator from '../assets/stix/indicator.png'
import infrastructure from '../assets/stix/infrastructure.png'
import intrusionSet from '../assets/stix/intrusion-set.png'
import ipv4Addr from '../assets/stix/ipv4-addr.png'
import location from '../assets/stix/location.png'
import malware from '../assets/stix/malware.png'
import observedData from '../assets/stix/observed-data.png'
import report from '../assets/stix/report.png'
import sighting from '../assets/stix/sighting.png'
import threatActor from '../assets/stix/threat-actor.png'
import tool from '../assets/stix/tool.png'
import url from '../assets/stix/url.png'
import vulnerability from '../assets/stix/vulnerability.png'
import windowsRegistryKey from '../assets/stix/windows-registry-key.png'
import alertIcon from '../assets/tabler/alert-triangle.svg?raw'
import building from '../assets/tabler/building-skyscraper.svg?raw'
import gavel from '../assets/tabler/gavel.svg?raw'
import packageIcon from '../assets/tabler/package.svg?raw'
import packageOff from '../assets/tabler/package-off.svg?raw'
import world from '../assets/tabler/world.svg?raw'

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
}

const uri = (svg: string): string => `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`

/** The lines of a Tabler icon in white: alone, and on a tile of the kind's colour. */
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

function look(
  label: string,
  background: string,
  border: string,
  size: number,
  shape: KindShape,
  svg?: string,
): KindLook {
  const icons = svg ? drawn(svg, background) : {}
  return { label, background, border, labelColor: '#ffffff', shape, size, ...icons }
}

/** A kind with a STIX icon: a disc of its own, so only its size is chosen here. */
const stix = (label: string, background: string, border: string, size: number, icon: string) => ({
  ...look(label, background, border, size, 'ellipse'),
  icon,
})

/** An icon with holes or bare lines, on a white disc: it shows on any background. */
const onDisc = (svg: string, middle: number) =>
  uri(
    svg.replace(
      '<path',
      `<circle cx="${middle}" cy="${middle}" r="${middle * 0.97}" fill="#ffffff"/><path`,
    ),
  )
const custom = onDisc(customObject, 90)

/** The icon of each STIX type, and of those MITRE adds. Any other is outside both: `custom`. */
const STIX_ICONS: Readonly<Record<string, string>> = Object.freeze({
  'attack-pattern': attackPattern,
  campaign,
  'course-of-action': coa,
  'domain-name': domainName,
  file,
  grouping,
  identity,
  indicator,
  infrastructure,
  'intrusion-set': intrusionSet,
  'ipv4-addr': ipv4Addr,
  location,
  malware,
  'observed-data': observedData,
  report,
  sighting,
  'threat-actor': threatActor,
  tool,
  url,
  vulnerability,
  'windows-registry-key': windowsRegistryKey,
  'x-mitre-analytic': onDisc(analytic, 42.5),
  'x-mitre-asset': onDisc(asset, 42.5),
  'x-mitre-data-component': onDisc(dataComponent, 42.5),
  'x-mitre-data-source': onDisc(dataSource, 42.5),
  'x-mitre-detection-strategy': onDisc(detectionStrategy, 42.5),
  'x-mitre-tactic': tactic,
})

/** A thing of a STIX file is known by its STIX id, which begins with its type. */
const STIX_ID = /^object:stix:([a-z0-9-]+)--/

/** The icon of a thing: of its STIX type when it comes from STIX, else of its kind. */
export function iconOf(id: string, kind?: string): string | null {
  const type = STIX_ID.exec(id)?.[1]
  if (type) return STIX_ICONS[type] ?? custom
  return (kind && LOOKS[kind]?.icon) || null
}

/** What draws each STIX type on the graph: a selector for its ids, and its icon. */
export const STIX_NODES: readonly { selector: string; icon: string; shape?: KindShape }[] = [
  { selector: 'node[id ^= "object:stix:"]', icon: custom },
  ...Object.entries(STIX_ICONS).map(([type, icon]) => ({
    selector: `node[id ^= "object:stix:${type}--"]`,
    icon,
    // MITRE draws it as a square.
    ...(type === 'x-mitre-tactic' ? { shape: 'round-rectangle' as const } : {}),
  })),
]

const EVENT_SIZE = 44

export const KIND_LOOKS: Readonly<Record<string, KindLook>> = Object.freeze({
  product: look('Product', '#2f7d8c', '#1b4e58', 34, 'round-hexagon', packageIcon),
  company: look('Company', '#5b6f2a', '#3a471a', 36, 'round-rectangle', building),
  country: look('Country', '#3f6fa8', '#26456a', 32, 'ellipse', world),
  'event.disaster': look('Disaster', '#a8452a', '#6c2a18', EVENT_SIZE, 'round-octagon', alertIcon),
  'event.shortage': look('Shortage', '#94591c', '#5e3810', EVENT_SIZE, 'round-octagon', packageOff),
  'event.rule': look('Trade rule', '#73539c', '#483364', EVENT_SIZE, 'round-octagon', gavel),
  'security.campaign': stix('Campaign', '#a0457f', '#672a51', EVENT_SIZE, campaign),
  'security.group': stix('Threat group', '#8c2f5b', '#591a38', 38, intrusionSet),
  'security.weakness': stix('Weakness', '#b5552f', '#76331a', 36, vulnerability),
  'security.malware': stix('Malware', '#a83a3a', '#6e2020', 34, malware),
  'security.analysis': stix('Analysis', '#55608f', '#343c5c', 34, report),
  'security.tool': stix('Tool', '#6a6f2f', '#43471a', 30, tool),
  'security.identity': stix('Party', '#4f7078', '#3a5156', 30, identity),
  'security.asset': stix('Asset', '#4c6272', '#2d3c47', 30, infrastructure),
  'security.location': stix('Location', '#3f7563', '#2e564a', 28, location),
  'security.tactic': stix('Tactic', '#7a4b1e', '#4d2d0f', 32, tactic),
  'security.technique': stix('Technique', '#a8601f', '#6e3c0f', 26, attackPattern),
  'security.mitigation': stix('Mitigation', '#3d7f4e', '#24502f', 24, coa),
  'security.detection': stix('Detection', '#4a6aa5', '#2c4169', 24, STIX_ICONS['x-mitre-detection-strategy']!),
  'security.indicator': stix('Indicator', '#7d6e24', '#574c16', 22, indicator),
  'security.observation': stix('Observation', '#77698c', '#4b4159', 22, observedData),
})

/** A colour each for the kinds above does not name: what a new module declares is told apart too. */
const SPARE: readonly (readonly [string, string])[] = [
  ['#3f6f9f', '#264463'],
  ['#8a5a2b', '#573818'],
  ['#5c7a34', '#394c20'],
  ['#8b4a6b', '#582e43'],
  ['#4b6a6a', '#2d4141'],
  ['#75559a', '#493561'],
]

/** The look of every kind that can be drawn: the ones above, and those the server has declared. */
export const LOOKS: Record<string, KindLook> = { ...KIND_LOOKS }

/** What the rest of the viewer reads of them (`graphTypeTraits.chrome`). */
export const CHROME: Record<
  string,
  { background: string; border: string; labelColor: string; legendLabel: string; icon?: string }
> = {}

function publish(kind: string): void {
  const { background, border, labelColor, label, icon } = LOOKS[kind]!
  CHROME[kind] = { background, border, labelColor, legendLabel: label, icon }
}
Object.keys(LOOKS).forEach(publish)

/** Gives each declared kind that has no look its own colour, the same one while the list is. */
export function learnKinds(
  declared: readonly { name: string; label: string; event?: boolean }[],
): void {
  const unknown = declared.filter((k) => !(k.name in KIND_LOOKS))
  unknown
    .sort((a, b) => a.name.localeCompare(b.name))
    .forEach((k, i) => {
      const [background, border] = SPARE[i % SPARE.length]!
      LOOKS[k.name] = k.event
        ? look(k.label, background, border, EVENT_SIZE, 'round-octagon')
        : look(k.label, background, border, 30, 'round-rectangle')
      publish(k.name)
    })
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
