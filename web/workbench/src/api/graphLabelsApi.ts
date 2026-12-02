import { fetchWithTimeout } from './httpClient'

/**
 * `GET /api/graph/labels`: the shown label of each written id the corpus rows know. For a node the
 * viewer holds only by id; since CADR-003 a topic id is no spelling of its label. An unknown id is
 * left out of the answer.
 */
export async function fetchShownLabels(ids: string[]): Promise<Record<string, string>> {
  const q = new URLSearchParams()
  for (const id of ids) {
    const t = id.trim()
    if (t) q.append('ids', t)
  }
  if (!q.toString()) return {}
  const res = await fetchWithTimeout(`/api/graph/labels?${q.toString()}`)
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(detail.trim() || `HTTP ${res.status}`)
  }
  const body = (await res.json()) as { labels?: Record<string, string> }
  return body.labels ?? {}
}
