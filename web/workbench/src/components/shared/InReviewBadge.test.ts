// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'

import InReviewBadge from './InReviewBadge.vue'

/** RFC-138 §6.1: an item in review says so; the server sends `audience` to an admin only. */
describe('InReviewBadge', () => {
  it('says "In review" for an item in review', () => {
    const w = mount(InReviewBadge, { props: { audience: 'review' } })
    expect(w.find('[data-testid="in-review-badge"]').text()).toBe('In review')
  })

  it.each([['public'], [null], [undefined]])('renders nothing for audience %s', (audience) => {
    const w = mount(InReviewBadge, { props: { audience } })
    expect(w.find('[data-testid="in-review-badge"]').exists()).toBe(false)
  })
})
