/**
 * A request to open an item's document: which item, and where in it (a search hit's passage). The
 * item's detail panel answers it; a place that only focuses the item needs no request, since the
 * panel opens a document as it loads one.
 */
import { defineStore } from 'pinia'
import { ref } from 'vue'

export interface DocumentRequest {
  metadataPath: string
  passage: string | null
  /** Tells two requests for one place apart. */
  seq: number
}

export const useDocumentReaderStore = defineStore('documentReader', () => {
  const request = ref<DocumentRequest | null>(null)
  let seq = 0
  /** The content type of the item the detail panel shows; null for a podcast episode. */
  const shownType = ref<string | null>(null)

  function ask(metadataPath: string, passage: string | null = null): void {
    seq += 1
    request.value = { metadataPath, passage, seq }
  }

  /** The waiting request for ``metadataPath``, taken once. */
  function take(metadataPath: string): DocumentRequest | null {
    const found = request.value
    if (!found || found.metadataPath !== metadataPath) return null
    request.value = null
    return found
  }

  /** Drops a request for another item: the reader went elsewhere before that item loaded. */
  function keepOnly(metadataPath: string): void {
    if (request.value && request.value.metadataPath !== metadataPath) request.value = null
  }

  return { request, shownType, ask, take, keepOnly }
})
