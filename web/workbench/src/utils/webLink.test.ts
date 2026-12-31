import { describe, expect, it } from 'vitest'
import { web } from './webLink'

describe('web', () => {
  it('keeps an http or https address and nothing else', () => {
    expect(web('https://a.test/x')).toBe('https://a.test/x')
    expect(web('HTTP://a.test')).toBe('HTTP://a.test')
    for (const no of ['javascript:alert(1)', 'data:text/html,x', ' https://a.test', '//a.test', '', null, undefined])
      expect(web(no)).toBe('')
  })
})
