/**
 * Node fill colors — graph-v3 L brand-palette pass. Shifts each type
 * toward a richer, less-neon tone while preserving hue separation so
 * dark + light themes both stay readable. Fixes the pre-L collision
 * where Entity_person and TopicCluster both rendered purple #9775fa;
 * Entity_person now reads amber (humans-as-warm), TopicCluster keeps
 * a distinct violet. Callers of ``graphNodeTypeChrome`` (chips, legend,
 * CIL topic pill) shift with the graph — the palette is a single
 * source of truth.
 */
import { graphTypeTraits } from "../extensions"
import { nodeKindLabel } from "./visualGroup"
import { contentTypeLabel, itemGroupLabel } from "./contentTypes"

export const GRAPH_NODE_UNKNOWN_FILL = "#868e96"

/** A type's chrome from `graphTypeTraits.chrome`, for types the viewer does not style itself. */
function traitChrome(type: string) {
  for (const t of graphTypeTraits.list()) {
    const c = t.chrome?.[type]
    if (c) return c
  }
  return undefined
}

export const graphNodeTypeStyles = Object.freeze({
  /** UI **E** chips use the same hex in ``searchResultActionStyles`` — keep in sync. */
  Episode: {
    background: "#4a6bc7",
    border: "#2f4a99",
    labelColor: "#ffffff",
  },
  Topic: {
    background: "#b078d0",
    border: "#6d3f8a",
    labelColor: "#0d1117",
  },
  TopicCluster: {
    background: "#8574c7",
    border: "#4f3f8a",
    labelColor: "#e9ecef",
  },
  Entity_person: {
    background: "#c49a28",
    border: "#8f6f10",
    labelColor: "#0d1117",
  },
  Entity_organization: {
    background: "#4e9b8f",
    border: "#2f6b62",
    labelColor: "#ffffff",
  },
  /**
   * KG schema 2.1 (#2057): a named thing that is neither a person nor a body of people —
   * an event, place, creative work or product. Slate, deliberately cooler than both
   * Entity_person (amber, humans-as-warm) and Entity_organization (teal), so a mis-kinded
   * node is visible at a glance rather than blending into either.
   */
  Entity_object: {
    background: "#6b7785",
    border: "#454e59",
    labelColor: "#ffffff",
  },
  Entity: {
    background: "#c49a28",
    border: "#8f6f10",
    labelColor: "#0d1117",
  },
  Podcast: {
    background: "#6b7fbc",
    border: "#3f5199",
    labelColor: "#ffffff",
  },
  /** UXS-019: a news article, in the ``news`` token (steel blue). */
  Article: {
    background: "#9fb7d0",
    border: "#3d5a7a",
    labelColor: "#111418",
  },
  /** #2849: an item of a content type an extension registers; sage, apart from episode and news. */
  Item: {
    background: "#a9b89a",
    border: "#5c6e4a",
    labelColor: "#111418",
  },
  /** UXS-019: a news source (a feed or an API query), the ``news`` token, darker. */
  NewsSource: {
    background: "#3d5a7a",
    border: "#26394d",
    labelColor: "#ffffff",
  },
} as const)

export const graphNodeTypesOrdered = Object.freeze([
  "Episode",
  "Topic",
  "TopicCluster",
  "Entity_person",
  "Entity_organization",
  "Podcast",
  "Article",
  "NewsSource",
  "Item",
] as const)

export type GraphVisualType = (typeof graphNodeTypesOrdered)[number] | "?" | "Entity"

/** The Types chip lists raw node types, so KG 3.0's ContentItem and Source read as their legend groups. */
export function graphNodeLegendLabel(rawKey: string): string {
  if (rawKey.startsWith("ContentItem:")) return contentTypeLabel(rawKey.slice("ContentItem:".length))
  const key = nodeKindLabel(rawKey)
  const trait = traitChrome(key)?.legendLabel
  if (trait && !(key in graphNodeTypeStyles)) return trait
  if (key === "Entity_person") return "Entity (person)"
  if (key === "Entity_organization") return "Entity (organization)"
  if (key === "TopicCluster") return "Topic cluster"
  if (key === "NewsSource") return "News source"
  if (key === "Item") return itemGroupLabel()
  return key
}

export function graphNodeFill(rawType: string): string {
  const type = nodeKindLabel(rawType)
  const styles = graphNodeTypeStyles as Record<string, { background: string }>
  const s = styles[type] || (type === "Entity" ? styles.Entity_person : undefined) || traitChrome(type)
  return s ? s.background : GRAPH_NODE_UNKNOWN_FILL
}

type NodeChrome = { background: string; border: string; labelColor: string }

/** Fill / border / label colors aligned with Cytoscape node styling (``visualGroupForNode`` keys). */
export function graphNodeTypeChrome(visualType: string): NodeChrome {
  const styles = graphNodeTypeStyles as Record<string, NodeChrome>
  let s = styles[visualType]
  if (!s && visualType === "Entity") {
    s = styles.Entity_person
  }
  if (!s) {
    const t = traitChrome(visualType)
    if (t) s = { background: t.background, border: t.border, labelColor: t.labelColor }
  }
  return (
    s ?? {
      background: GRAPH_NODE_UNKNOWN_FILL,
      border: "#495057",
      labelColor: "#ffffff",
    }
  )
}
