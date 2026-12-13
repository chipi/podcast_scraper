/**
 * Whether a new artifact only adds to what is drawn, allowing a node to change layer prefix.
 *
 * The merged GI+KG graph keys a node `g:` (GI) or `k:` (KG). An expand appends artifacts in chunks,
 * and a later chunk can bring a node drawn as KG-only from a GI artifact, which re-keys it `g:`
 * (S7, 2026-12-13: `k:org:national-treasury` became `g:org:national-treasury`). That is the same
 * node, as `resolveHandoffCandidateNode` already treats it, not a removal.
 *
 * Returns the renames (drawn id to its id in `next`) when every drawn id is in `next` as is or under
 * its other prefix, else `null` (something drawn is gone: not an append).
 */
export function appendRenames(drawn: Iterable<string>, next: ReadonlySet<string>): Map<string, string> | null {
  const renames = new Map<string, string>()
  for (const id of drawn) {
    if (next.has(id)) continue
    const flipped = id.startsWith('g:') ? `k:${id.slice(2)}` : id.startsWith('k:') ? `g:${id.slice(2)}` : null
    if (flipped === null || !next.has(flipped)) return null
    renames.set(id, flipped)
  }
  return renames
}
