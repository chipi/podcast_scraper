// @vitest-environment happy-dom
import { mount, type VueWrapper } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// TranscriptViewerDialog fetches the transcript text, an optional audio HEAD
// probe, and an optional segments sidecar — all through fetchWithTimeout. We
// mock that single entry point and route by URL + method.
const fetchWithTimeout = vi.fn()
vi.mock('../../api/httpClient', () => ({
  fetchWithTimeout: (...args: unknown[]) => fetchWithTimeout(...args),
  DEFAULT_VIEWER_FETCH_TIMEOUT_MS: 120_000,
}))

import TranscriptViewerDialog, {
  type TranscriptViewerOpenPayload,
} from './TranscriptViewerDialog.vue'

type Exposed = {
  open: (p: TranscriptViewerOpenPayload) => Promise<void>
  close: () => void
  seekToMs: (ms: number) => void
}

const mounted: VueWrapper[] = []
afterEach(() => {
  while (mounted.length) mounted.pop()!.unmount()
  fetchWithTimeout.mockReset()
})

function mockResponse(opts: {
  ok?: boolean
  status?: number
  body?: string
  contentLength?: string | null
}): Response {
  const { ok = true, status = 200, body = '', contentLength = null } = opts
  const headers = new Map<string, string>()
  if (contentLength != null) {
    headers.set('content-length', contentLength)
  }
  return {
    ok,
    status,
    headers: { get: (k: string) => headers.get(k.toLowerCase()) ?? null },
    text: async () => body,
  } as unknown as Response
}

/**
 * Default router: transcript GET returns `transcriptBody`, segments sidecar GET
 * returns 404 (none), audio HEAD probe returns 404 (hidden player). Tests can
 * override via `routeOverride`.
 */
function installFetchRouter(opts: {
  transcript?: Response | (() => Response | Promise<Response>)
  segments?: Response
  audioHead?: Response
} = {}) {
  fetchWithTimeout.mockImplementation(
    async (url: string, init?: { method?: string }) => {
      const method = init?.method ?? 'GET'
      if (method === 'HEAD' || url.includes('/api/corpus/media')) {
        return opts.audioHead ?? mockResponse({ ok: false, status: 404 })
      }
      if (url.includes('.segments.json')) {
        return opts.segments ?? mockResponse({ ok: false, status: 404 })
      }
      // transcript text-file route
      if (typeof opts.transcript === 'function') {
        return opts.transcript()
      }
      return opts.transcript ?? mockResponse({ ok: true, body: '' })
    },
  )
}

function mountDialog() {
  const w = mount(TranscriptViewerDialog, { attachTo: document.body })
  mounted.push(w)
  return w
}

function exposed(w: VueWrapper): Exposed {
  return w.vm as unknown as Exposed
}

function basePayload(
  over: Partial<TranscriptViewerOpenPayload> = {},
): TranscriptViewerOpenPayload {
  return {
    corpusRoot: '/corpus',
    transcriptRelpath: 'transcripts/ep1.txt',
    rawTabUrl: 'https://example.test/raw',
    ...over,
  }
}

const dialogEl = (w: VueWrapper) =>
  w.get('[data-testid="transcript-viewer-dialog"]').element as HTMLDialogElement

// Flush microtasks so the awaited fetch chain inside open() settles.
const settle = async (w: VueWrapper) => {
  await Promise.resolve()
  await Promise.resolve()
  await w.vm.$nextTick()
  await Promise.resolve()
  await w.vm.$nextTick()
}

describe('TranscriptViewerDialog', () => {
  beforeEach(() => {
    installFetchRouter()
  })

  it('renders a closed dialog with the static title before open()', () => {
    const w = mountDialog()
    expect(dialogEl(w).open).toBe(false)
    // Title now rendered by the shared AppDialog (its own generated id).
    expect(w.get('[data-testid="transcript-viewer-dialog"] h2').text()).toBe('Transcript')
  })

  it('opens the modal and shows loading then the transcript body', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'hello transcript world' }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(dialogEl(w).open).toBe(true)
    const body = w.get('[data-testid="transcript-viewer-body"]')
    expect(body.text()).toContain('hello transcript world')
  })

  it('renders header subtitle, audio label, and char-range label from payload', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'x' }) })
    const w = mountDialog()
    await exposed(w).open(
      basePayload({
        subtitle: 'Episode 42',
        audioTimingLabel: '00:10 – 00:20',
        charPositionLabel: 'Characters 0–60',
      }),
    )
    await settle(w)
    expect(w.text()).toContain('Episode 42')
    expect(w.text()).toContain('00:10 – 00:20')
    const charRange = w.get('[data-testid="transcript-viewer-char-range"]')
    expect(charRange.text()).toContain('Characters 0–60')
  })

  it('renders the raw-tab link from rawTabUrl', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'x' }) })
    const w = mountDialog()
    await exposed(w).open(basePayload({ rawTabUrl: 'https://raw.test/t.txt' }))
    await settle(w)
    const link = w.get('[data-testid="transcript-viewer-open-raw"]')
    expect(link.attributes('href')).toBe('https://raw.test/t.txt')
    expect(link.attributes('target')).toBe('_blank')
  })

  it('highlights a single GI char range via charStart/charEnd', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'ABCDEFGHIJ' }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload({ charStart: 2, charEnd: 5 }))
    await settle(w)
    const mark = w.get('[data-testid="transcript-viewer-highlight"]')
    expect(mark.text()).toBe('CDE')
  })

  it('highlights merged multi-span ranges via charRanges', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: '0123456789' }),
    })
    const w = mountDialog()
    await exposed(w).open(
      basePayload({
        charRanges: [
          { charStart: 1, charEnd: 3 },
          { charStart: 6, charEnd: 8 },
        ],
      }),
    )
    await settle(w)
    const marks = w.findAll('[data-testid="transcript-viewer-highlight"]')
    expect(marks).toHaveLength(2)
    expect(marks[0].text()).toBe('12')
    expect(marks[1].text()).toBe('67')
  })

  it('renders plain full text when no highlight range is given', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'just plain text' }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(w.get('[data-testid="transcript-viewer-body"]').text()).toContain(
      'just plain text',
    )
    expect(w.find('[data-testid="transcript-viewer-highlight"]').exists()).toBe(false)
  })

  it('shows an error message when the transcript fetch rejects', async () => {
    installFetchRouter({
      transcript: () => {
        throw new Error('network boom')
      },
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(w.text()).toContain('network boom')
    expect(w.find('[data-testid="transcript-viewer-body"]').exists()).toBe(false)
  })

  it('shows an HTTP error message on a non-ok transcript response', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: false, status: 503 }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(w.text()).toContain('HTTP 503 loading transcript')
  })

  it('shows the oversized message when Content-Length exceeds maxBytes', async () => {
    installFetchRouter({
      transcript: mockResponse({
        ok: true,
        body: 'small',
        contentLength: String(10 * 1024 * 1024),
      }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload({ maxBytes: 1024 }))
    await settle(w)
    expect(w.text()).toContain('too large to load in the viewer')
    expect(w.find('[data-testid="transcript-viewer-body"]').exists()).toBe(false)
  })

  it('renders a timeline disclosure when the segments sidecar loads', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'body text' }),
      segments: mockResponse({
        ok: true,
        body: JSON.stringify([
          { start: 0, end: 1.5, text: 'first' },
          { start: 1.5, end: 3, text: 'second' },
        ]),
      }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    const timeline = w.find('[data-testid="transcript-viewer-timeline"]')
    expect(timeline.exists()).toBe(true)
    expect(w.text()).toContain('Timeline (2 segments)')
    expect(timeline.text()).toContain('first')
  })

  // Item 74's shape (database, 2026-12-12): two voices once named alike share one turn line.
  const BODY_74 =
    'SPEAKER_02: Welcome, Maurice.\n' +
    'Maurice Glasman: Lovely to be here. So as a Blue Labour supporter, what matters most?\n'
  const sidecar74 = (second: string) =>
    mockResponse({
      ok: true,
      body: JSON.stringify([
        { start: 0, end: 2, text: 'Welcome, Maurice.', speaker_label: 'SPEAKER_02' },
        { start: 2, end: 4, text: 'Lovely to be here.', speaker_label: 'Maurice Glasman' },
        {
          start: 4,
          end: 8,
          text: 'So as a Blue Labour supporter, what matters most?',
          speaker_label: second,
        },
      ]),
    })

  it("starts the other voice's own line from the sidecar, the highlight on the same words", async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: BODY_74 }),
      segments: sidecar74('SPEAKER_02'),
    })
    const w = mountDialog()
    const start = BODY_74.indexOf('Blue Labour')
    await exposed(w).open(basePayload({ charStart: start, charEnd: start + 'Blue Labour'.length }))
    await settle(w)
    await settle(w)
    const body = w.get('[data-testid="transcript-viewer-body"]').element.textContent
    expect(body).toBe(
      'SPEAKER_02: Welcome, Maurice.\n' +
        'Maurice Glasman: Lovely to be here.\n' +
        'SPEAKER_02: So as a Blue Labour supporter, what matters most?\n',
    )
    expect(w.get('[data-testid="transcript-viewer-highlight"]').text()).toBe('Blue Labour')
  })

  it('gives a same-label continuation no new line', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: BODY_74 }),
      segments: sidecar74('Maurice Glasman'),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    await settle(w)
    expect(w.get('[data-testid="transcript-viewer-body"]').element.textContent?.trim()).toBe(
      BODY_74.trim(),
    )
  })

  it('shows the text as it is when no sidecar loads', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: BODY_74 }) })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    await settle(w)
    expect(w.get('[data-testid="transcript-viewer-body"]').element.textContent?.trim()).toBe(
      BODY_74.trim(),
    )
  })

  it('omits the timeline when no segments sidecar is available', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'body text' }),
      segments: mockResponse({ ok: false, status: 404 }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(w.find('[data-testid="transcript-viewer-timeline"]').exists()).toBe(false)
  })

  it('renders the audio player when the HEAD probe succeeds', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'body' }),
      audioHead: mockResponse({ ok: true, status: 200 }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(w.find('[data-testid="transcript-viewer-audio"]').exists()).toBe(true)
  })

  it('hides the audio player when the HEAD probe 404s', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'body' }),
      audioHead: mockResponse({ ok: false, status: 404 }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(w.find('[data-testid="transcript-viewer-audio"]').exists()).toBe(false)
  })

  // Batch 3: the episode detail names the audio (``audio_relative_path`` while the run's file is
  // on disk, else the enclosure ``audio_url``); the dialog plays it with no probe.
  const heads = () =>
    fetchWithTimeout.mock.calls.filter(
      ([url, init]) => init?.method === 'HEAD' || String(url).includes('/api/corpus/media'),
    )

  it('plays the run’s file the detail names, without a probe', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'body' }) })
    const w = mountDialog()
    await exposed(w).open(
      basePayload({
        audioRelativePath: 'feeds/f/run_1/media/ep1.m4a',
        audioUrl: 'https://cdn.example/ep1.mp3',
      }),
    )
    await settle(w)
    const src = w.find('[data-testid="transcript-viewer-audio"]').attributes('src') ?? ''
    expect(src).toContain('/api/corpus/media')
    expect(decodeURIComponent(src)).toContain('feeds/f/run_1/media/ep1.m4a')
    expect(heads()).toEqual([])
  })

  it('plays the enclosure when the run keeps no file, without a probe', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'body' }) })
    const w = mountDialog()
    await exposed(w).open(
      basePayload({ audioRelativePath: null, audioUrl: 'https://cdn.example/ep1.mp3' }),
    )
    await settle(w)
    expect(w.find('[data-testid="transcript-viewer-audio"]').attributes('src')).toBe(
      'https://cdn.example/ep1.mp3',
    )
    expect(heads()).toEqual([])
  })

  it('shows no player when the detail names no audio', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'body' }) })
    const w = mountDialog()
    await exposed(w).open(basePayload({ audioRelativePath: null, audioUrl: null }))
    await settle(w)
    expect(w.find('[data-testid="transcript-viewer-audio"]').exists()).toBe(false)
    expect(heads()).toEqual([])
  })

  it('hides the player when the audio fails to load', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'body' }) })
    const w = mountDialog()
    await exposed(w).open(basePayload({ audioUrl: 'https://cdn.example/gone.mp3' }))
    await settle(w)
    const audio = w.find('[data-testid="transcript-viewer-audio"]')
    expect(audio.exists()).toBe(true)
    await audio.trigger('error')
    await settle(w)
    expect(w.find('[data-testid="transcript-viewer-audio"]').exists()).toBe(false)
  })

  it('I5: timeline rows become seek buttons that seek the player when audio is present', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'body text' }),
      audioHead: mockResponse({ ok: true, status: 200 }),
      segments: mockResponse({
        ok: true,
        body: JSON.stringify([
          { start: 0, end: 1.5, text: 'first' },
          { start: 1.5, end: 3, text: 'second' },
        ]),
      }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    const seekBtn = w.find('[data-testid="transcript-viewer-timeline-seek-1"]')
    expect(seekBtn.exists()).toBe(true)
    expect(seekBtn.attributes('aria-label')).toContain('Play from')
    const audio = w.get('[data-testid="transcript-viewer-audio"]').element as HTMLAudioElement
    let seeked = 0
    Object.defineProperty(audio, 'currentTime', {
      configurable: true,
      get: () => seeked,
      set: (v: number) => {
        seeked = v
      },
    })
    await seekBtn.trigger('click')
    expect(seeked).toBe(1.5) // segment 1 startSec 1.5 → seekToMs(1500) → currentTime 1.5s
  })

  it('I5: timeline rows are non-interactive text when no audio is available', async () => {
    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'body text' }),
      audioHead: mockResponse({ ok: false, status: 404 }),
      segments: mockResponse({
        ok: true,
        body: JSON.stringify([{ start: 0, end: 1.5, text: 'first' }]),
      }),
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(w.find('[data-testid="transcript-viewer-timeline"]').exists()).toBe(true)
    expect(w.find('[data-testid="transcript-viewer-timeline-seek-0"]').exists()).toBe(false)
  })

  it('closes via the Close button and stops dialog.open', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'b' }) })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(dialogEl(w).open).toBe(true)
    await w.get('button').trigger('click') // first button in header is Close
    expect(dialogEl(w).open).toBe(false)
  })

  it('closes via the exposed close() method', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'b' }) })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    exposed(w).close()
    await w.vm.$nextTick()
    expect(dialogEl(w).open).toBe(false)
  })

  it('closes when a backdrop click hits the dialog element itself', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'b' }) })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    const el = dialogEl(w)
    // target === dialog element → treated as a backdrop click.
    await w.get('[data-testid="transcript-viewer-dialog"]').trigger('click')
    expect(el.open).toBe(false)
  })

  it('does not close when a click originates from inside the dialog content', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'b' }) })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    // Click the title (a child) — target !== dialog element → stays open.
    await w.get('[data-testid="transcript-viewer-dialog"] h2').trigger('click')
    expect(dialogEl(w).open).toBe(true)
  })

  it('reopening resets prior error state', async () => {
    installFetchRouter({
      transcript: () => {
        throw new Error('first boom')
      },
    })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    expect(w.text()).toContain('first boom')

    installFetchRouter({
      transcript: mockResponse({ ok: true, body: 'recovered body' }),
    })
    await exposed(w).open(basePayload())
    await settle(w)
    expect(w.text()).not.toContain('first boom')
    expect(w.get('[data-testid="transcript-viewer-body"]').text()).toContain(
      'recovered body',
    )
  })

  describe('a translated episode (Studio walk S2)', () => {
    function routeBoth() {
      fetchWithTimeout.mockImplementation(async (url: string, init?: { method?: string }) => {
        if ((init?.method ?? 'GET') === 'HEAD' || url.includes('.segments.json')) {
          return mockResponse({ ok: false, status: 404 })
        }
        return mockResponse({
          ok: true,
          body: url.includes('ep1.es.txt')
            ? 'Bienvenidos a Sesiones de Sendero.'
            : 'Welcome back to Trail Sessions.',
        })
      })
    }

    it('shows no language switch for an episode served in one language', async () => {
      routeBoth()
      const w = mountDialog()
      await exposed(w).open(basePayload())
      await settle(w)
      expect(w.find('[data-testid="transcript-viewer-language"]').exists()).toBe(false)
    })

    it('switches to the source transcript and back', async () => {
      routeBoth()
      const w = mountDialog()
      await exposed(w).open(
        basePayload({ originalTranscriptRelpath: 'transcripts/ep1.es.txt', originalLanguage: 'es' }),
      )
      await settle(w)
      const body = () => w.get('[data-testid="transcript-viewer-body"]').text()
      expect(body()).toContain('Welcome back to Trail Sessions.')
      const original = w.get('[data-testid="transcript-viewer-language-original"]')
      expect(original.text()).toBe('Original (ES)')
      await original.trigger('click')
      await settle(w)
      expect(body()).toContain('Bienvenidos a Sesiones de Sendero.')
      await w.get('[data-testid="transcript-viewer-language-en"]').trigger('click')
      await settle(w)
      expect(body()).toContain('Welcome back to Trail Sessions.')
    })

    it('a switch back before the source transcript answers keeps the English (stale answer dropped)', async () => {
      // a0b2e22b1's body has its own stale-generation gate: a late answer for an earlier switch
      // must not overwrite the body the reader switched to since.
      let releaseSource: (r: Response) => void = () => {}
      fetchWithTimeout.mockImplementation(async (url: string, init?: { method?: string }) => {
        if ((init?.method ?? 'GET') === 'HEAD' || url.includes('.segments.json')) {
          return mockResponse({ ok: false, status: 404 })
        }
        if (url.includes('ep1.es.txt')) {
          return new Promise<Response>((resolve) => {
            releaseSource = resolve
          })
        }
        return mockResponse({ ok: true, body: 'Welcome back to Trail Sessions.' })
      })
      const w = mountDialog()
      await exposed(w).open(
        basePayload({ originalTranscriptRelpath: 'transcripts/ep1.es.txt', originalLanguage: 'es' }),
      )
      await settle(w)
      await w.get('[data-testid="transcript-viewer-language-original"]').trigger('click')
      await settle(w)
      await w.get('[data-testid="transcript-viewer-language-en"]').trigger('click')
      await settle(w)
      releaseSource(mockResponse({ ok: true, body: 'Bienvenidos a Sesiones de Sendero.' }))
      await settle(w)
      const body = w.get('[data-testid="transcript-viewer-body"]').text()
      expect(body).toContain('Welcome back to Trail Sessions.')
      expect(body).not.toContain('Bienvenidos')
    })

    it('a failed source transcript can be asked for again with the same button', async () => {
      // The failed fetch left Original pressed, and a press on the pressed button did nothing, so
      // the source transcript could be retried only by going to English first (advisor, a0b2e22b1).
      let sourceFails = true
      fetchWithTimeout.mockImplementation(async (url: string, init?: { method?: string }) => {
        if ((init?.method ?? 'GET') === 'HEAD' || url.includes('.segments.json')) {
          return mockResponse({ ok: false, status: 404 })
        }
        if (url.includes('ep1.es.txt')) {
          return sourceFails
            ? mockResponse({ ok: false, status: 503 })
            : mockResponse({ ok: true, body: 'Bienvenidos a Sesiones de Sendero.' })
        }
        return mockResponse({ ok: true, body: 'Welcome back to Trail Sessions.' })
      })
      const w = mountDialog()
      await exposed(w).open(
        basePayload({ originalTranscriptRelpath: 'transcripts/ep1.es.txt', originalLanguage: 'es' }),
      )
      await settle(w)
      const original = w.get('[data-testid="transcript-viewer-language-original"]')
      await original.trigger('click')
      await settle(w)
      expect(original.attributes('aria-pressed')).toBe('true')
      expect(w.text()).toContain('HTTP 503 loading transcript')
      sourceFails = false
      await original.trigger('click')
      await settle(w)
      expect(w.get('[data-testid="transcript-viewer-body"]').text()).toContain('Bienvenidos a Sesiones de Sendero.')
    })

    it('marks the passage on the English only: its offsets index the English text', async () => {
      routeBoth()
      const w = mountDialog()
      await exposed(w).open(
        basePayload({
          originalTranscriptRelpath: 'transcripts/ep1.es.txt',
          charStart: 0,
          charEnd: 7,
          charPositionLabel: 'Characters 0–7',
        }),
      )
      await settle(w)
      expect(w.get('[data-testid="transcript-viewer-highlight"]').text()).toBe('Welcome')
      await w.get('[data-testid="transcript-viewer-language-original"]').trigger('click')
      await settle(w)
      expect(w.find('[data-testid="transcript-viewer-highlight"]').exists()).toBe(false)
      expect(w.find('[data-testid="transcript-viewer-char-range"]').exists()).toBe(false)
    })
  })

  it('exposes seekToMs without throwing when no audio element is mounted', async () => {
    installFetchRouter({ transcript: mockResponse({ ok: true, body: 'b' }) })
    const w = mountDialog()
    await exposed(w).open(basePayload())
    await settle(w)
    // No audio player rendered (HEAD 404 by default) → seek is queued, no throw.
    expect(() => exposed(w).seekToMs(2000)).not.toThrow()
    expect(() => exposed(w).seekToMs(-5)).not.toThrow()
  })
})
