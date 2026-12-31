import { fetchWithTimeout } from './httpClient'

export interface DocumentSegment {
  seq: number
  text: string
  start_ms?: number | null
  speaker?: string | null
}

export interface DocumentQuote {
  text: string
  start_seq: number
  start_offset: number
  end_seq: number
  end_offset: number
  speaker?: string | null
  section?: string | null
  page?: number | null
  /** False: its range is in another document than the one shown. */
  in_text: boolean
}

export interface DocumentInsight {
  id: string
  text: string
  insight_type: string
  quotes: DocumentQuote[]
}

export interface ItemDocumentResponse {
  metadata_relative_path: string
  item_id: string
  content_type: string
  title: string
  publish_date?: string | null
  /** Where it was published. */
  link?: string | null
  text_shown: boolean
  /** What the item's source says of its use, when its type knows. */
  source_terms?: { name: string; licence: string; url?: string | null } | null
  /** The thing a shown dataset states for this same item. */
  catalogued_as?: {
    id: string
    label: string
    dataset: string
    licence?: string | null
    licence_url?: string | null
    credit?: string | null
  } | null
  text_reason?: 'type_does_not_show_text' | 'no_document' | null
  kind?: string | null
  kinds?: string[]
  total_segments: number
  offset: number
  segments: DocumentSegment[]
  target_seq?: number | null
  insights: DocumentInsight[]
  entities: { id: string; type: string; label: string }[]
}

export interface FetchItemDocumentOptions {
  kind?: string
  offset?: number
  limit?: number
  /** A search hit's passage (``<kind>.p<n>``): without ``offset``, the page holding it. */
  passage?: string
  context?: boolean
}

export async function fetchItemDocument(
  corpusPath: string,
  metadataRelpath: string,
  options: FetchItemDocumentOptions = {},
): Promise<ItemDocumentResponse> {
  const q = new URLSearchParams({ path: corpusPath.trim(), metadata_relpath: metadataRelpath })
  if (options.kind) q.set('kind', options.kind)
  if (options.offset != null) q.set('offset', String(options.offset))
  if (options.limit != null) q.set('limit', String(options.limit))
  if (options.passage) q.set('passage', options.passage)
  if (options.context === false) q.set('context', 'false')
  const res = await fetchWithTimeout(`/api/corpus/items/document?${q.toString()}`)
  if (!res.ok) {
    const t = await res.text()
    throw new Error(t || `HTTP ${res.status}`)
  }
  return (await res.json()) as ItemDocumentResponse
}
