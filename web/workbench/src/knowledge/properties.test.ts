import { describe, expect, it } from 'vitest'

import { shownProperties, type KnowledgeProperty } from './properties'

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

  it('shows nothing that no type declares, nothing empty, and nothing the caller shows itself', () => {
    const got = shownProperties(
      declared,
      { number: 'CVE-2024-1709', role: '', products: [], secret_field: 'x', where: [4.9, 52.3], proof: [{ quote: 'q' }] },
      ['number'],
    )
    expect(got).toEqual([])
  })
})
