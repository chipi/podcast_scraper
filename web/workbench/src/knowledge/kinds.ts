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

/**
 * The layout of each link type, by its canvas name: long enough for its word between two icons.
 * Filled when the server's link types arrive, before anything of theirs is drawn.
 */
export const LINK_LAYOUT: Record<string, { length: number; elasticity: number }> = {}
