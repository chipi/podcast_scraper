import { graphTypeTraits } from '../extensions'

/** The image a build declares for a node (`graphTypeTraits.iconOf`) or for its type (`chrome`), shown
 *  in place of its letter. */
export function graphTypeIcon(visualType: string, nodeId?: string | null): string | null {
  for (const t of graphTypeTraits.list()) {
    const icon = (nodeId && t.iconOf?.(nodeId)) || t.chrome?.[visualType]?.icon
    if (icon) return icon
  }
  return null
}

/** Single-letter glyph for a graph visual group (matches graph legend intent). */
export function graphTypeAvatarLetter(visualType: string): string {
  if (visualType === 'TopicCluster') return 'TC'
  if (visualType === 'Entity_person') return 'P'
  if (visualType === 'Entity_organization') return 'O'
  // #2057: without a glyph the legend showed a third colour it never named, so the slate nodes
  // read as "some other thing" rather than as the Object kind.
  if (visualType === 'Entity_object') return 'T'
  // A module's kind (``security.tactic``) reads by its own word, not by the module's.
  const own = visualType.slice(visualType.indexOf('.') + 1)
  const base = own.split('_')[0] ?? own
  const c = base.trim()[0]
  return c ? c.toUpperCase() : '?'
}
