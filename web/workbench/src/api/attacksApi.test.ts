import { beforeEach, describe, expect, it, vi } from 'vitest'

const http = vi.hoisted(() => ({ fetchWithTimeout: vi.fn() }))
vi.mock('./httpClient', () => http)

import { fetchAttack, fetchAttacks } from './attacksApi'

const reply = (status: number, body: string) => new Response(body, { status })

describe('attacksApi', () => {
  beforeEach(() => vi.clearAllMocks())

  it('asks for a day only when one is given', async () => {
    http.fetchWithTimeout.mockImplementation(async () => reply(200, '{"total":0,"attacks":[]}'))
    await fetchAttacks({ q: 'x', touching: false, limit: 50, offset: 0 })
    expect(http.fetchWithTimeout).toHaveBeenLastCalledWith('/api/attacks?q=x&touching=false&limit=50&offset=0')
    await fetchAttacks({ q: 'x', touching: false, limit: 50, offset: 0, asOf: '2026-01-03' })
    expect(http.fetchWithTimeout).toHaveBeenLastCalledWith(
      '/api/attacks?q=x&touching=false&limit=50&offset=0&as_of=2026-01-03',
    )
    http.fetchWithTimeout.mockImplementation(async () => reply(200, '{}'))
    await fetchAttack('object:a', '2026-01-03')
    expect(http.fetchWithTimeout).toHaveBeenLastCalledWith('/api/attacks/one?id=object%3Aa&as_of=2026-01-03')
  })

  it('says what went wrong in the server’s words, not in its wrapping', async () => {
    http.fetchWithTimeout.mockImplementation(async () =>
      reply(422, '{"detail":"2999-01-01 is a day that has not come"}'),
    )
    await expect(fetchAttack('object:a', '2999-01-01')).rejects.toThrow(/^2999-01-01 is a day that has not come$/)
    http.fetchWithTimeout.mockImplementation(async () => reply(500, 'it broke'))
    await expect(fetchAttack('object:a')).rejects.toThrow(/^it broke$/)
    http.fetchWithTimeout.mockImplementation(async () => reply(502, ''))
    await expect(fetchAttack('object:a')).rejects.toThrow(/^HTTP 502$/)
  })
})
