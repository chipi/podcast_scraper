// @vitest-environment happy-dom
import { mount } from '@vue/test-utils'
import { afterEach, describe, expect, it } from 'vitest'
import { defineComponent, h, ref } from 'vue'

import { tabViews } from '../../extensions'
import RisksView from './RisksView.vue'

/** A view that counts its clicks, and can ask for the graph or for another view. */
function view(name: string) {
  return defineComponent({
    name,
    emits: ['go-graph', 'go-view'],
    setup(_, { emit }) {
      const clicks = ref(0)
      return () =>
        h('div', { 'data-testid': `view-${name}` }, [
          h('button', { 'data-testid': `${name}-count`, onClick: () => clicks.value++ }, String(clicks.value)),
          h('button', { 'data-testid': `${name}-graph`, onClick: () => emit('go-graph', 'node-1') }),
          h('button', { 'data-testid': `${name}-other`, onClick: () => emit('go-view', 'second') }),
          h('button', { 'data-testid': `${name}-nobody`, onClick: () => emit('go-view', 'not-registered') }),
        ])
    },
  })
}

describe('the Risks tab hosts the views that modules register', () => {
  afterEach(() => tabViews.reset())

  it('shows one button per view of this tab, in order, and the first view', () => {
    tabViews.register({ id: 'second', tab: 'risks', label: 'Second', order: 10, component: view('second') })
    tabViews.register({ id: 'first', tab: 'risks', label: 'First', order: 0, component: view('first') })
    tabViews.register({ id: 'elsewhere', tab: 'another-tab', label: 'Elsewhere', component: view('elsewhere') })
    const page = mount(RisksView)
    expect(page.findAll('button[data-testid^="risks-"]').map((b) => b.text())).toEqual(['First', 'Second'])
    expect(page.find('[data-testid="view-first"]').exists()).toBe(true)
    expect(page.find('[data-testid="view-second"]').exists()).toBe(false)
    expect(page.get('[data-testid="risks-first"]').attributes('aria-pressed')).toBe('true')
  })

  it('shows nothing of a module that is not installed', () => {
    tabViews.register({ id: 'first', tab: 'risks', label: 'First', component: view('first') })
    const page = mount(RisksView)
    expect(page.findAll('button[data-testid^="risks-"]')).toHaveLength(1)
    // A view asks for one that nobody registered: the page stays where it is.
    void page.get('[data-testid="first-nobody"]').trigger('click')
    expect(page.find('[data-testid="view-first"]').exists()).toBe(true)
  })

  it('opens another view when a view asks for it, and passes the graph request on', async () => {
    tabViews.register({ id: 'first', tab: 'risks', label: 'First', component: view('first') })
    tabViews.register({ id: 'second', tab: 'risks', label: 'Second', order: 10, scrolls: true, component: view('second') })
    const page = mount(RisksView)
    await page.get('[data-testid="first-graph"]').trigger('click')
    expect(page.emitted('go-graph')).toEqual([['node-1']])
    await page.get('[data-testid="first-other"]').trigger('click')
    expect(page.find('[data-testid="view-first"]').exists()).toBe(false)
    expect(page.get('[data-testid="view-second"]').element.parentElement?.className).toContain('overflow-y-auto')
    await page.get('[data-testid="second-graph"]').trigger('click')
    expect(page.emitted('go-graph')).toHaveLength(2)
  })

  it('keeps the state of a view that asks for it, and not of another', async () => {
    tabViews.register({ id: 'first', tab: 'risks', label: 'First', keepAlive: true, component: view('first') })
    tabViews.register({ id: 'second', tab: 'risks', label: 'Second', order: 10, component: view('second') })
    const page = mount(RisksView)
    await page.get('[data-testid="first-count"]').trigger('click')
    await page.get('[data-testid="risks-second"]').trigger('click')
    await page.get('[data-testid="second-count"]').trigger('click')
    await page.get('[data-testid="risks-first"]').trigger('click')
    expect(page.get('[data-testid="first-count"]').text()).toBe('1')
    await page.get('[data-testid="risks-second"]').trigger('click')
    expect(page.get('[data-testid="second-count"]').text()).toBe('0')
  })

  it('gives a kept view its scrolling box too', async () => {
    tabViews.register({ id: 'first', tab: 'risks', label: 'First', keepAlive: true, scrolls: true, component: view('first') })
    tabViews.register({ id: 'second', tab: 'risks', label: 'Second', order: 10, component: view('second') })
    const page = mount(RisksView)
    const box = page.get('[data-testid="view-first"]').element.parentElement as HTMLElement
    expect(box.className).toContain('overflow-y-auto')
    await page.get('[data-testid="first-count"]').trigger('click')
    await page.get('[data-testid="risks-second"]').trigger('click')
    expect(page.get('[data-testid="view-second"]').element.parentElement?.className).toBe('contents')
    await page.get('[data-testid="risks-first"]').trigger('click')
    expect(page.get('[data-testid="first-count"]').text()).toBe('1')
  })

  it('says nothing when no module registered a view', () => {
    const page = mount(RisksView)
    expect(page.findAll('button')).toHaveLength(0)
  })
})
