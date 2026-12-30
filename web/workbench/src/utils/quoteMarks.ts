/** Where a quote falls in one segment. Its offsets count characters (code points), not UTF-16 units. */
export interface QuoteSpan {
  start_seq: number
  start_offset: number
  end_seq: number
  end_offset: number
}

export function markSegment(
  text: string,
  seq: number,
  span: QuoteSpan | null,
): { before: string; marked: string; after: string } {
  if (!span || seq < span.start_seq || seq > span.end_seq) {
    return { before: text, marked: '', after: '' }
  }
  const chars = Array.from(text)
  const from = seq === span.start_seq ? span.start_offset : 0
  const to = seq === span.end_seq ? span.end_offset : chars.length
  return {
    before: chars.slice(0, from).join(''),
    marked: chars.slice(from, to).join(''),
    after: chars.slice(to).join(''),
  }
}
