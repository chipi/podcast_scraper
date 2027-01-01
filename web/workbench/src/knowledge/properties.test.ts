import { describe, expect, it } from 'vitest'

import { MOST_LISTED, sameShown, shownProperties, type KnowledgeProperty } from './properties'

const declared: KnowledgeProperty[] = [
  { name: 'role', label: 'Role', kind: 'text', definition: '' },
  { name: 'listed_on', label: 'Listed on', kind: 'day', definition: '' },
  { name: 'products', label: 'Product named', kind: 'list', definition: '' },
  { name: 'references', label: 'Reports that say so', kind: 'links', definition: '' },
  { name: 'file', label: 'File', kind: 'link', definition: '' },
  { name: 'truncated', label: 'More than were kept', kind: 'yes_no', definition: '' },
  { name: 'where', label: 'Where', kind: 'point', definition: '' },
  { name: 'proof', label: 'The words it rests on', kind: 'proof', definition: '' },
  { name: 'number', label: 'Number', kind: 'text', definition: '' },
]

describe('what a source says is shown by what the type declares', () => {
  it('shows each declared property that has a value, in the declared order and by its kind', () => {
    const got = shownProperties(declared, {
      references: ['https://www.cisa.gov/a', 'javascript:alert(1)', 'https://unit42.paloaltonetworks.com/b'],
      products: ['ScreenConnect', 'Gate'],
      listed_on: '2024-02-22T00:00:00Z',
      role: 'initial access broker',
      file: 'https://orkl.eu/f.pdf',
      truncated: true,
    })
    expect(got.map((p) => [p.label, p.text])).toEqual([
      ['Role', 'initial access broker'],
      ['Listed on', '2024-02-22'],
      ['Product named', 'ScreenConnect, Gate'],
      ['Reports that say so', ''],
      ['File', ''],
      ['More than were kept', 'yes'],
    ])
    // A link is shown by the place it leads to, and only a web address is one.
    expect(got[3]!.links).toEqual([
      { href: 'https://www.cisa.gov/a', text: 'cisa.gov' },
      { href: 'https://unit42.paloaltonetworks.com/b', text: 'unit42.paloaltonetworks.com' },
    ])
    expect(got[4]!.links).toEqual([{ href: 'https://orkl.eu/f.pdf', text: 'orkl.eu' }])
  })

  it('writes out the first of a long list and says how many more there are', () => {
    const many = Array.from({ length: MOST_LISTED + 30 }, (_, i) => `1.${i}`)
    const [got] = shownProperties(declared, { products: many })
    expect(got!.text.startsWith('1.0, 1.1, ')).toBe(true)
    expect(got!.text.endsWith(', and 30 more')).toBe(true)
    expect(got!.text.split(', ')).toHaveLength(MOST_LISTED + 1)
  })

  it('tells two shown properties apart by their words and by where their links lead', () => {
    const one = shownProperties(declared, { file: 'https://a.test/x.pdf', role: 'broker' })
    const other = shownProperties(declared, { file: 'https://b.test/y.pdf', role: 'broker' })
    const [role, file] = one
    expect(sameShown(role!, other[0]!)).toBe(true)
    // Both are shown with no words of their own: the place they lead to is what differs.
    expect(sameShown(file!, other[1]!)).toBe(false)
    expect(sameShown(file!, file!)).toBe(true)
  })

  it('shows nothing that no type declares, nothing empty, and nothing the caller shows itself', () => {
    const got = shownProperties(
      declared,
      { number: 'CVE-2024-1709', role: '', products: [], secret_field: 'x', where: [4.9, 52.3], proof: [{ quote: 'q' }] },
      ['number'],
    )
    expect(got).toEqual([])
  })
})
