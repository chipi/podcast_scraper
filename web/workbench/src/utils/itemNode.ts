/**
 * The item node (an episode or any other content item) as each artifact kind names it: KG 3.0 has
 * `ContentItem` / `item_id` / `published_at`; GI (3.1, as served) has `Episode` / `episode_id` /
 * `publish_date`. Readers that draw both kinds ask here; no name is translated.
 */
import type { ArtifactData, RawGraphNode } from '../types/artifact'

export function isItemNode(n: RawGraphNode | null | undefined): boolean {
  return n?.type === 'ContentItem' || n?.type === 'Episode'
}

/** The item's publish time as the artifact states it: `published_at` (KG), else `publish_date` (GI). */
export function itemPublishedAt(props: Record<string, unknown> | undefined): unknown {
  return props?.published_at ?? props?.publish_date
}

/** The item's logical id from its own node: GI's `properties.episode_id`; a KG 3.0 item has none. */
export function itemNodeEpisodeId(n: RawGraphNode | null | undefined): string {
  const v = n?.type === 'Episode' ? n.properties?.episode_id : undefined
  return typeof v === 'string' ? v.trim() : ''
}

/** The artifact's root item id: `item_id` (KG), else `episode_id` (GI). */
export function artifactItemId(data: ArtifactData): string | null {
  const v = data.item_id ?? data.episode_id
  return typeof v === 'string' ? v : null
}

/** The root key a merged artifact takes its id under: the first artifact's own. */
export function artifactItemIdKey(data: ArtifactData): 'item_id' | 'episode_id' {
  return 'episode_id' in data && !('item_id' in data) ? 'episode_id' : 'item_id'
}
