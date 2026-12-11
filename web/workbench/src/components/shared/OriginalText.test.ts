// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'

import OriginalText from './OriginalText.vue'

describe('OriginalText (#2776 step 7)', () => {
  it('shows each source text it is given, labelled', () => {
    const w = mount(OriginalText, {
      props: { title: 'Diez años del acuerdo', show: 'El Hilo', description: 'Una década después.' },
    })
    const text = w.get('[data-testid="original-text"]').text()
    expect(text).toContain('Original title: Diez años del acuerdo')
    expect(text).toContain('Original show name: El Hilo')
    expect(text).toContain('Original description: Una década después.')
  })

  it('renders nothing for an English item, which has no originals', () => {
    const w = mount(OriginalText, { props: { title: null, show: undefined, description: '  ' } })
    expect(w.find('[data-testid="original-text"]').exists()).toBe(false)
  })
})
