import { describe, expect, it } from 'vitest'
import {
  corpusTextFileViewUrl,
} from './transcriptSourceDisplay'

describe('corpusTextFileViewUrl', () => {
  it('asks for the shown body only when told to', () => {
    expect(corpusTextFileViewUrl('/r', 'a.txt')).not.toContain('shown')
    const u = corpusTextFileViewUrl('/r', 'a.txt', { shown: true })
    expect(new URL(u, 'http://x.test').searchParams.get('shown')).toBe('1')
  })

  it('builds encoded query string (percent-encoding; avoids +/space ambiguity in query)', () => {
    const u = corpusTextFileViewUrl('/my root', 'feeds/x/transcript.txt')
    expect(u.startsWith('/api/corpus/text-file?')).toBe(true)
    expect(u).toContain('relpath=feeds%2Fx%2Ftranscript.txt')
    expect(u).toContain('path=%2Fmy%20root')
    expect(new URL(u, 'http://x.test').searchParams.get('path')).toBe('/my root')
    expect(new URL(u, 'http://x.test').searchParams.get('relpath')).toBe('feeds/x/transcript.txt')
  })
})
