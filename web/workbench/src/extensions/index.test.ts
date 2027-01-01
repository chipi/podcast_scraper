import { describe, expect, it } from 'vitest'

import { extensionPoint, mainTabs } from './index'

describe('extensionPoint', () => {
  it('lists entries by order, then registration order', () => {
    const p = extensionPoint<{ id: string; order?: number }>('test')
    p.register({ id: 'b', order: 20 })
    p.register({ id: 'a' })
    p.register({ id: 'c', order: 20 })
    p.register({ id: 'd', order: 10 })
    expect(p.list().map((e) => e.id)).toEqual(['a', 'd', 'b', 'c'])
  })

  it('refuses a second entry with the same id', () => {
    const p = extensionPoint<{ id: string }>('test')
    p.register({ id: 'x' })
    expect(() => p.register({ id: 'x' })).toThrow(/test: "x" is already registered/)
  })

  it('reset empties the list', () => {
    const p = extensionPoint<{ id: string }>('test')
    p.register({ id: 'x' })
    p.reset()
    expect(p.list()).toEqual([])
  })
})

describe('mainTabs', () => {
  it('refuses a tab that takes the id of one of the viewer\'s own', () => {
    const page = { template: '<p />' }
    expect(() => mainTabs.register({ id: 'graph', label: 'Mine', component: page })).toThrow(
      /"graph" is a tab of the viewer itself/,
    )
    mainTabs.register({ id: 'mine', label: 'Mine', component: page })
    expect(mainTabs.list().map((t) => t.id)).toEqual(['mine'])
    mainTabs.reset()
    expect(mainTabs.list()).toEqual([])
  })
})
