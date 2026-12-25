/** Raw GI/KG JSON graph shapes (loosely typed). */

export interface RawGraphNode {
  id?: string | number
  type?: string
  properties?: Record<string, unknown>
  /** Cytoscape compound parent id (topic cluster overlay). */
  parent?: string
}

export interface RawGraphEdge {
  type?: string
  from?: string | number
  to?: string | number
  /** Optional per-edge attribute bag (weight, contributing_insight_ids,
   *  source hint on synthetic edges, …). Analogous to `RawGraphNode.properties`
   *  — payloads vary across GI, KG, and lens-synthesised edges. */
  properties?: Record<string, unknown>
}

export interface ArtifactData {
  nodes?: RawGraphNode[]
  edges?: RawGraphEdge[]
  item_id?: string
  /** GI's root id (KG 3.0 names it ``item_id``). */
  episode_id?: string
  model_version?: string
  prompt_version?: string
  extraction?: { model_version?: string; extracted_at?: string; document_ref?: string }
  [key: string]: unknown
}

export type ArtifactKind = 'gi' | 'kg' | 'both' | 'unknown'

export interface ParsedArtifact {
  name: string
  kind: ArtifactKind
  episodeId: string | null
  nodes: number
  edges: number
  nodeTypes: Record<string, number>
  data: ArtifactData
  /**
   * Corpus-root-relative path to the loaded `.gi.json` / `.kg.json` (API load only).
   * Used to resolve bare `document_ref` filenames next to the artifact on disk.
   */
  sourceCorpusRelPath?: string | null
  /**
   * When multiple GI files are merged, ``sourceCorpusRelPath`` is null; map each
   * ``item_id`` (from GI JSON) to that episode's ``.gi.json`` corpus-relative path
   * so Quote nodes can resolve ``document_ref`` per episode.
   */
  sourceCorpusRelPathByEpisodeId?: Record<string, string> | null
}

export interface GraphFilterState {
  allowedTypes: Record<string, boolean>
  /** Edge `type` string from artifact; `(unknown)` when missing. */
  allowedEdgeTypes: Record<string, boolean>
  /**
   * Selected feed_id to filter ContentItem nodes by; ``null`` = all feeds.
   * ContentItem nodes carry ``properties.feed_id`` after #658 pipeline change;
   * other node types are pruned by connectivity to a matching ContentItem.
   */
  graphFeedFilterId: string | null
}
