// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import { defineComponent, h } from 'vue'

import OriginalText from './OriginalText.vue'

describe('OriginalText (#2776 step 7)', () => {
  it('shows each source text it is given, labelled', () => {
    const w = mount(OriginalText, {
      props: { title: 'Diez años del acuerdo', show: 'La Trama', description: 'Una década después.' },
    })
    const text = w.get('[data-testid="original-text"]').text()
    expect(text).toContain('Original title: Diez años del acuerdo')
    expect(text).toContain('Original show name: La Trama')
    expect(text).toContain('Original description: Una década después.')
  })

  describe('a long original description (Studio walk finding B, 2026-12-12)', () => {
    const long = 'Una década después. '.repeat(20)

    it('is clamped to two lines: no block class beats the clamp', () => {
      const w = mount(OriginalText, { props: { description: long } })
      const line = w.get('[data-testid="original-text-line"]')
      expect(line.classes()).toContain('line-clamp-2')
      expect(line.classes()).not.toContain('block')
    })

    it('expands and collapses with Show more / Show less', async () => {
      const w = mount(OriginalText, { props: { description: long } })
      const toggle = w.get('[data-testid="original-text-toggle"]')
      expect(toggle.text()).toBe('Show more')
      expect(toggle.attributes('aria-expanded')).toBe('false')
      await toggle.trigger('click')
      expect(w.get('[data-testid="original-text-line"]').classes()).not.toContain('line-clamp-2')
      expect(toggle.text()).toBe('Show less')
      expect(toggle.attributes('aria-expanded')).toBe('true')
      await toggle.trigger('click')
      expect(w.get('[data-testid="original-text-line"]').classes()).toContain('line-clamp-2')
    })

    it('a toggle inside a clickable row does not click the row', async () => {
      let rowClicks = 0
      const Row = defineComponent({
        setup: () => () =>
          h('div', { onClick: () => (rowClicks += 1) }, [h(OriginalText, { description: long })]),
      })
      const w = mount(Row)
      await w.get('[data-testid="original-text-toggle"]').trigger('click')
      expect(rowClicks).toBe(0)
    })

    it('offers no toggle for short originals', () => {
      const w = mount(OriginalText, { props: { title: 'Diez años', description: 'Una década después.' } })
      expect(w.find('[data-testid="original-text-toggle"]').exists()).toBe(false)
    })
  })

  it('renders nothing for an English item, which has no originals', () => {
    const w = mount(OriginalText, { props: { title: null, show: undefined, description: '  ' } })
    expect(w.find('[data-testid="original-text"]').exists()).toBe(false)
  })
})
