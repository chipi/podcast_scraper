import type { RawGraphNode } from "../types/artifact"
import { isExtensionType, itemKindLabel } from "./contentTypes"

/** What the viewer calls KG 3.0's item and source node types (its legend groups, rails and chips). */
const NODE_KIND_LABEL: Record<string, string> = { ContentItem: "Episode", Source: "Podcast" }

/** The kind a raw node type is shown as: ``ContentItem`` as Episode, ``Source`` as Podcast, any other as is.
 *  ``contentType`` is the node's own: an extension's item takes its type's card kind. */
export function nodeKindLabel(rawType: string, contentType?: unknown): string {
  if (rawType.startsWith("ContentItem:")) return "Item"
  if (rawType === "ContentItem" && isExtensionType(contentType)) return itemKindLabel(contentType)
  return NODE_KIND_LABEL[rawType] ?? rawType
}

/** A node's key in the Types filter: its raw type, and an extension type's items each by their
 *  own type (``ContentItem:<type>``), so they are counted, named and hidden apart from episodes. */
export function nodeTypeKey(n: RawGraphNode): string {
  const raw = n.type || "?"
  const own = n.properties?.content_type
  return raw === "ContentItem" && isExtensionType(own) ? `${raw}:${own}` : raw
}

/** The two groups an item node is drawn as: an episode, or an extension type's item. */
export function isItemGroup(group: string): boolean {
  return group === "Episode" || group === "Item"
}

/** Cytoscape selector of every drawn item node. */
export const ITEM_NODES_SELECTOR = 'node[type = "Episode"], node[type = "Item"]'

/**
 * vis-network group / Cytoscape data.type for styling. Entity split by kind / entity_kind.
 */
export function visualGroupForNode(n: RawGraphNode | null | undefined): string {
  if (!n || typeof n !== "object") return "?"
  const t = typeof n.type === "string" ? n.type : "?"
  if (t === "TopicCluster") return "TopicCluster"
  // KG 3.0: a ContentItem is drawn as an Episode and a Source as a Podcast (the legend's groups).
  // UXS-019: a news item and its source keep their content type and source kind, so they are
  // drawn as news, not as podcasts.
  if (t === "ContentItem") {
    if (n.properties?.content_type === "news_article") return "Article"
    // Another type's item is its own group, never an Episode.
    return isExtensionType(n.properties?.content_type) ? "Item" : "Episode"
  }
  if (t === "Source") return n.properties?.source_kind === "news" ? "NewsSource" : "Podcast"
  // RFC-097 v3.0: Person + Organization are first-class typed nodes; both
  // map to their existing visual groups so legend / metrics / stylesheet
  // surfaces treat them uniformly with legacy v1.x Entity(kind=...) shapes.
  if (t === "Person") return "Entity_person"
  if (t === "Organization") return "Entity_organization"
  // KG schema 2.1 (#2057). Without this, Object fell through the `t !== 'Entity'` return below
  // as the raw string 'Object', which has no entry in graphNodeTypeStyles — so every Object
  // rendered in the unknown-node grey with no legend entry.
  if (t === "Object") return "Entity_object"
  if (t !== "Entity") return t
  const p = n.properties || {}
  const kindRaw = typeof p.kind === "string" ? p.kind.trim().toLowerCase() : ""
  if (kindRaw === "org") return "Entity_organization"
  if (kindRaw === "person") return "Entity_person"
  const raw = p.entity_kind
  if (typeof raw !== "string" || !raw.trim()) {
    // #2057: an absent kind is NOT evidence of personhood. The backend classifier stopped
    // defaulting to person for exactly this reason; the viewer had the same bug, so a legacy
    // Entity with no kind was drawn as a human.
    return "Entity_object"
  }
  const k = raw.trim().toLowerCase()
  const isOrg =
    k === "organization" ||
    k === "org" ||
    k === "company" ||
    k === "corporation" ||
    k === "institution"
  if (isOrg) return "Entity_organization"
  if (k === "person") return "Entity_person"
  // Anything else the extractor emitted is a named thing we cannot place — the `object`
  // catch-all, not a person (#2057).
  return "Entity_object"
}

export function visualNodeTypeCounts(nodes: RawGraphNode[]): Record<string, number> {
  const nt: Record<string, number> = {}
  const arr = Array.isArray(nodes) ? nodes : []
  for (const n of arr) {
    const g = visualGroupForNode(n)
    nt[g] = (nt[g] || 0) + 1
  }
  return nt
}
