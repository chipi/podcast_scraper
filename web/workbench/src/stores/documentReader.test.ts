import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it } from 'vitest'

import { useDocumentReaderStore } from './documentReader'

describe('documentReader', () => {
  beforeEach(() => setActivePinia(createPinia()))

  it('gives a request once, and only to its item', () => {
    const reader = useDocumentReaderStore()
    reader.ask('a.json', 'memo.p7')
    expect(reader.take('b.json')).toBeNull()
    expect(reader.take('a.json')?.passage).toBe('memo.p7')
    expect(reader.take('a.json')).toBeNull()
  })

  it('forgets a request once another item is opened', () => {
    const reader = useDocumentReaderStore()
    reader.ask('a.json', 'memo.p7')
    reader.keepOnly('a.json')
    expect(reader.request?.passage).toBe('memo.p7')
    reader.keepOnly('b.json')
    expect(reader.take('a.json')).toBeNull()
  })
})
