// @vitest-environment happy-dom
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { ItemDocumentResponse } from '../../api/itemDocumentApi'
import { useShellStore } from '../../stores/shell'
import { markSegment } from '../../utils/quoteMarks'
import DocumentReader from './DocumentReader.vue'

const fetchItemDocument = vi.fn()
vi.mock('../../api/itemDocumentApi', () => ({
  fetchItemDocument: (...args: unknown[]) => fetchItemDocument(...args),
}))

const quote = {
  text: 'zebra index',
  start_seq: 250,
  start_offset: 4,
  end_seq: 250,
  end_offset: 15,
  speaker: null,
  section: 'Outlook',
  page: 3,
  in_text: true,
}

function page(offset: number, limit: number, over: Partial<ItemDocumentResponse> = {}): ItemDocumentResponse {
  const total = 300
  const segments = []
  for (let seq = offset; seq < Math.min(total, offset + limit); seq += 1) {
    segments.push({ seq, text: seq === 250 ? 'The zebra index rose.\n\n' : `Paragraph ${seq}.\n\n` })
  }
  return {
    metadata_relative_path: 'sources/memo/m.metadata.json',
    item_id: 'item:memo:1',
    content_type: 'memo',
    title: 'Memo one',
    text_shown: true,
    total_segments: total,
    offset,
    segments,
    insights: [{ id: 'i1', text: 'The index went up.', insight_type: 'claim', quotes: [quote] }],
    entities: [{ id: 'org:issuer', type: 'org', label: 'The issuer' }],
    ...over,
  }
}

function answering(over: Partial<ItemDocumentResponse> = {}): void {
  fetchItemDocument.mockImplementation(
    (_root: string, _path: string, o: { offset?: number; limit?: number; context?: boolean; passage?: string }) => {
      const offset = o.offset ?? (o.passage ? 240 : 0)
      const got = page(offset, o.limit ?? 100, over)
      if (o.passage) got.target_seq = 250
      if (o.context === false) return Promise.resolve({ ...got, insights: [], entities: [] })
      return Promise.resolve(got)
    },
  )
}

async function reader(props: Record<string, unknown> = {}) {
  const shell = useShellStore()
  shell.corpusPath = '/c'
  shell.healthStatus = 'ok'
  const w = mount(DocumentReader, {
    props: { metadataPath: 'sources/memo/m.metadata.json', ...props },
    attachTo: document.body,
  })
  await flushPromises()
  return w
}

const seqs = (w: Awaited<ReturnType<typeof reader>>) =>
  w.findAll('[data-testid="document-segment"]').map((s) => Number(s.attributes('data-seq')))

describe('DocumentReader', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    fetchItemDocument.mockReset()
    Element.prototype.scrollIntoView = vi.fn()
  })

  it('shows one page of the text, the insights, their quotes and the entities', async () => {
    answering()
    const w = await reader()
    expect(seqs(w)).toEqual([...Array(100).keys()])
    expect(w.text()).toContain('The index went up.')
    expect(w.text()).toContain('zebra index')
    expect(w.text()).toContain('Outlook')
    expect(w.text()).toContain('The issuer')
  })

  it('adds the next page on request, and an earlier one above', async () => {
    answering()
    const w = await reader()
    await w.get('[data-testid="document-more"]').trigger('click')
    await flushPromises()
    expect(seqs(w)).toEqual([...Array(200).keys()])
    expect(w.find('[data-testid="document-earlier"]').exists()).toBe(false)
  })

  it('goes from a quote to its place, loading the page that holds it, and marks it', async () => {
    answering()
    const w = await reader()
    await w.get('[data-testid="document-quote"]').trigger('click')
    await flushPromises()
    expect(seqs(w)).toContain(250)
    expect(w.get('[data-seq="250"] mark').text()).toBe('zebra index')
    expect(w.find('[data-testid="document-earlier"]').exists()).toBe(true)
    await w.get('[data-testid="document-earlier"]').trigger('click')
    await flushPromises()
    expect(seqs(w)[0]).toBeLessThan(240)
    // The page already read stays below the earlier one, with no gap and nothing twice.
    expect(seqs(w)).toEqual([...Array(seqs(w).length).keys()].map((i) => i + seqs(w)[0]!))
    expect(seqs(w)).toContain(250)
  })

  it('opens at a search hit’s passage', async () => {
    answering()
    const w = await reader({ passage: 'memo.p250' })
    expect(fetchItemDocument.mock.calls[0]![2]).toMatchObject({ passage: 'memo.p250' })
    expect(seqs(w)).toContain(250)
    expect(w.get('[data-seq="250"]').attributes('data-target')).toBe('true')
  })

  it('leads to where an item was published when its text is not shown', async () => {
    const link = 'https://lab.test/report'
    answering({ text_shown: false, text_reason: 'type_does_not_show_text', segments: [], total_segments: 0, link })
    const w = await reader()
    expect(w.get('[data-testid="document-link"]').attributes('href')).toBe(link)
  })

  it('says what the source allows and where a list of reports has the item', async () => {
    answering({
      text_shown: false,
      text_reason: 'type_does_not_show_text',
      segments: [],
      total_segments: 0,
      source_terms: { name: 'ORKL', licence: 'The library states no licence.', url: 'javascript:alert(1)' },
      catalogued_as: { id: 'object:orkl:h1', label: 'A report', dataset: 'ORKL reports', licence: 'CC0', credit: 'By ORKL' },
    })
    const w = await reader()
    const terms = w.get('[data-testid="document-terms"]')
    expect(terms.text()).toContain('From ORKL. The library states no licence.')
    expect(terms.find('a').exists()).toBe(false)
    expect(w.find('[data-testid="document-range"]').exists()).toBe(false)
    const listed = w.get('[data-testid="document-catalogued"]').text()
    for (const part of ['Listed in ORKL reports as “A report”', 'Licence of the list: CC0', 'By ORKL'])
      expect(listed).toContain(part)
  })

  it('says the text is not shown for a type that does not show it', async () => {
    answering({ text_shown: false, text_reason: 'type_does_not_show_text', segments: [], total_segments: 0 })
    const w = await reader()
    expect(w.get('[data-testid="document-no-text"]').text()).toContain('does not show')
    expect(w.find('[data-testid="document-link"]').exists()).toBe(false)
    expect(w.find('[data-testid="document-terms"]').exists()).toBe(false)
    expect(w.find('[data-testid="document-range"]').exists()).toBe(false)
    expect(w.find('[data-testid="document-catalogued"]').exists()).toBe(false)
    expect(w.text()).toContain('The issuer')
    expect(w.find('[data-testid="document-more"]').exists()).toBe(false)
    expect(w.get('[data-testid="document-quote"]').attributes('disabled')).toBeDefined()
  })
})

describe('markSegment', () => {
  const span = { start_seq: 2, start_offset: 2, end_seq: 3, end_offset: 1 }

  it('cuts by characters, not UTF-16 units, across segments', () => {
    expect(markSegment('😀abc', 2, span)).toEqual({ before: '😀a', marked: 'bc', after: '' })
    expect(markSegment('xyz', 3, span)).toEqual({ before: '', marked: 'x', after: 'yz' })
    expect(markSegment('other', 4, span)).toEqual({ before: 'other', marked: '', after: '' })
  })
})
