import { describe, expect, it } from 'vitest'
import { appendRenames } from './graphAppendRenames'

/**
 * An expand appends artifacts in chunks; a later chunk can bring a KG-only node (`k:`) from a GI
 * artifact, and the merge then keys it `g:` (S7, 2026-12-13: `k:org:national-treasury` became
 * `g:org:national-treasury` and the whole graph was redrawn). A prefix flip is the same node.
 */
describe('appendRenames', () => {
  it('a plain superset renames nothing', () => {
    expect(appendRenames(['g:a', 'k:b'], new Set(['g:a', 'k:b', 'g:c']))).toEqual(new Map())
  })

  it('a drawn node under its other layer prefix is a rename, either way', () => {
    expect(appendRenames(['k:org:x', 'g:a'], new Set(['g:org:x', 'g:a']))).toEqual(new Map([['k:org:x', 'g:org:x']]))
    expect(appendRenames(['g:org:x'], new Set(['k:org:x']))).toEqual(new Map([['g:org:x', 'k:org:x']]))
  })

  it('a drawn node gone under both prefixes is not an append', () => {
    expect(appendRenames(['g:a', 'k:gone'], new Set(['g:a']))).toBeNull()
    expect(appendRenames(['plain'], new Set(['g:plain']))).toBeNull()
  })

  it('a node still present as is is kept, even when its flipped id also appears', () => {
    expect(appendRenames(['k:x'], new Set(['k:x', 'g:x']))).toEqual(new Map())
  })
})
