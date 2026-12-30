/**
 * How the kinds of things datasets state look: a colour each, and an icon where the STIX set has one
 * (`assets/stix/LICENSE.md`). A kind with no icon shows its letter, as any other node type does.
 */
import attackPattern from '../assets/stix/attack-pattern.png'
import campaign from '../assets/stix/campaign.png'
import coa from '../assets/stix/coa.png'
import identity from '../assets/stix/identity.png'
import indicator from '../assets/stix/indicator.png'
import infrastructure from '../assets/stix/infrastructure.png'
import intrusionSet from '../assets/stix/intrusion-set.png'
import location from '../assets/stix/location.png'
import malware from '../assets/stix/malware.png'
import observedData from '../assets/stix/observed-data.png'
import report from '../assets/stix/report.png'
import tool from '../assets/stix/tool.png'
import vulnerability from '../assets/stix/vulnerability.png'

export interface KindLook {
  /** The kind's name until the server's registry has answered. */
  label: string
  background: string
  border: string
  labelColor: string
  icon?: string
}

const look = (label: string, background: string, border: string, icon?: string): KindLook => ({
  label,
  background,
  border,
  labelColor: '#ffffff',
  icon,
})

export const KIND_LOOKS: Readonly<Record<string, KindLook>> = Object.freeze({
  product: look('Product', '#2f7d8c', '#1b4e58'),
  company: look('Company', '#5b6f2a', '#3a471a'),
  country: look('Country', '#3f6fa8', '#26456a'),
  'event.disaster': look('Disaster', '#a8452a', '#6c2a18'),
  'event.shortage': look('Shortage', '#94591c', '#5e3810'),
  'event.rule': look('Trade rule', '#73539c', '#483364'),
  'security.technique': look('Technique', '#a8601f', '#6e3c0f', attackPattern),
  'security.tactic': look('Tactic', '#7a4b1e', '#4d2d0f'),
  'security.malware': look('Malware', '#a83a3a', '#6e2020', malware),
  'security.tool': look('Tool', '#6a6f2f', '#43471a', tool),
  'security.group': look('Threat group', '#8c2f5b', '#591a38', intrusionSet),
  'security.campaign': look('Campaign', '#a0457f', '#672a51', campaign),
  'security.mitigation': look('Mitigation', '#3d7f4e', '#24502f', coa),
  'security.weakness': look('Weakness', '#b5552f', '#76331a', vulnerability),
  'security.asset': look('Asset', '#4c6272', '#2d3c47', infrastructure),
  'security.detection': look('Detection', '#4a6aa5', '#2c4169'),
  'security.indicator': look('Indicator', '#7d6e24', '#574c16', indicator),
  'security.report': look('Report', '#55608f', '#343c5c', report),
  'security.identity': look('Party', '#4f7078', '#3a5156', identity),
  'security.location': look('Location', '#3f7563', '#2e564a', location),
  'security.observation': look('Observation', '#77698c', '#4b4159', observedData),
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
export function learnKinds(declared: readonly { name: string; label: string }[]): void {
  const unknown = declared.filter((k) => !(k.name in KIND_LOOKS))
  unknown
    .sort((a, b) => a.name.localeCompare(b.name))
    .forEach((k, i) => {
      const [background, border] = SPARE[i % SPARE.length]!
      LOOKS[k.name] = look(k.label, background, border)
      publish(k.name)
    })
}

/**
 * The layout of each link type, by its canvas name: long enough for its word between two icons.
 * Filled when the server's link types arrive, before anything of theirs is drawn.
 */
export const LINK_LAYOUT: Record<string, { length: number; elasticity: number }> = {}
