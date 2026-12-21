// @vitest-environment happy-dom
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it } from 'vitest'

import { useAuthStore } from '../../stores/auth'
import AudienceChip from './AudienceChip.vue'

const OPTION = (v: string) => `[data-testid="audience-option-${v}"]`

/** RFC-138 §6.1 (d): the operator narrows a list or a search to the shows in review or the
 *  published ones. The server ignores the parameter for anyone else, so the chip is the
 *  operator's alone: auth off (the tailnet operator serve) or an admin. */
describe('AudienceChip', () => {
  beforeEach(() => setActivePinia(createPinia()))

  const mountChip = (modelValue = 'all') =>
    mount(AudienceChip, { props: { modelValue, testid: 'library-chip-audience' } })

  it('offers All, In review and Published, the current one pressed', () => {
    const w = mountChip('review')
    expect(w.get('[data-testid="library-chip-audience"]').attributes('role')).toBe('group')
    expect(['all', 'review', 'public'].map((v) => w.get(OPTION(v)).text())).toEqual([
      'All',
      'In review',
      'Published',
    ])
    expect(w.get(OPTION('review')).attributes('aria-pressed')).toBe('true')
    expect(w.get(OPTION('all')).attributes('aria-pressed')).toBe('false')
  })

  it('emits the value picked', async () => {
    const w = mountChip('all')
    await w.get(OPTION('public')).trigger('click')
    expect(w.emitted('update:modelValue')).toEqual([['public']])
  })

  it('is shown to an admin when auth is on', () => {
    const auth = useAuthStore()
    auth.enabled = true
    auth.user = { user_id: 'u', email: 'a@b.c', name: 'A', role: 'admin' } as never
    expect(mountChip().find('[data-testid="library-chip-audience"]').exists()).toBe(true)
  })

  it('is not shown to a creator, for whom the server ignores it', () => {
    const auth = useAuthStore()
    auth.enabled = true
    auth.user = { user_id: 'u', email: 'a@b.c', name: 'A', role: 'creator' } as never
    expect(mountChip().find('[data-testid="library-chip-audience"]').exists()).toBe(false)
  })
})
