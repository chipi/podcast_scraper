// @vitest-environment node
import { afterEach, describe, expect, it, vi } from 'vitest'
import { armLayoutWatchdog, layoutWatchdog } from './layoutWatchdog'

describe('layoutWatchdog', () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it('scales with the elements laid out, from a 15 s floor', () => {
    expect(layoutWatchdog.ms(10)).toBe(15_000)
    expect(layoutWatchdog.ms(6_000)).toBe(180_000)
  })

  it('expires once when nothing settles it, and a late settle reports it fired', () => {
    vi.useFakeTimers()
    const expire = vi.fn()
    const settle = armLayoutWatchdog(10, expire)
    vi.advanceTimersByTime(15_000)
    expect(expire).toHaveBeenCalledExactlyOnceWith(15_000)
    expect(settle()).toBe(false)
  })

  it('never expires once settled', () => {
    vi.useFakeTimers()
    const expire = vi.fn()
    const settle = armLayoutWatchdog(10, expire)
    expect(settle()).toBe(true)
    vi.advanceTimersByTime(60_000)
    expect(expire).not.toHaveBeenCalled()
    expect(settle()).toBe(false)
  })
})
