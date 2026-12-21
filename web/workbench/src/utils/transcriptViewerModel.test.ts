import { describe, expect, it } from 'vitest'
import {
  applyTurnBreaks,
  buildTranscriptHighlightSegments,
  DEFAULT_TRANSCRIPT_VIEWER_MAX_BYTES,
  parseTranscriptSegmentsJson,
  runsWithTurnBreaks,
  segmentsSidecarRelpathFromTranscriptRelpath,
  splitTranscriptAroundHighlight,
  transcriptExceedsMaxBytes,
  turnBreaks,
} from './transcriptViewerModel'

describe('segmentsSidecarRelpathFromTranscriptRelpath', () => {
  it('maps .txt to .segments.json', () => {
    expect(segmentsSidecarRelpathFromTranscriptRelpath('feeds/x/transcripts/ep.txt')).toBe(
      'feeds/x/transcripts/ep.segments.json',
    )
  })

  it('maps .cleaned.txt to .cleaned.segments.json', () => {
    expect(segmentsSidecarRelpathFromTranscriptRelpath('transcripts/foo.cleaned.txt')).toBe(
      'transcripts/foo.cleaned.segments.json',
    )
  })

  it('maps .adfree.txt to .adfree.segments.json (#974 processing base)', () => {
    expect(segmentsSidecarRelpathFromTranscriptRelpath('transcripts/01 - ep.adfree.txt')).toBe(
      'transcripts/01 - ep.adfree.segments.json',
    )
  })

  it('trims and normalizes slashes', () => {
    expect(segmentsSidecarRelpathFromTranscriptRelpath('  a\\\\b.txt  ')).toBe('a/b.segments.json')
  })
})

describe('parseTranscriptSegmentsJson', () => {
  it('parses Whisper-style list', () => {
    const raw = [
      { start: 0, end: 1.5, text: 'Hi' },
      { start: 1.5, end: 3, text: ' there' },
    ]
    const s = parseTranscriptSegmentsJson(raw)
    expect(s).toHaveLength(2)
    expect(s![0]).toMatchObject({ startSec: 0, endSec: 1.5, text: 'Hi' })
  })

  it('accepts start_time / end_time aliases', () => {
    const s = parseTranscriptSegmentsJson([{ start_time: 2, end_time: 4, text: 'x' }])
    expect(s).toHaveLength(1)
    expect(s![0].startSec).toBe(2)
    expect(s![0].endSec).toBe(4)
  })

  it('returns null for empty or invalid', () => {
    expect(parseTranscriptSegmentsJson([])).toBeNull()
    expect(parseTranscriptSegmentsJson(null)).toBeNull()
    expect(parseTranscriptSegmentsJson([{ foo: 1 }])).toBeNull()
  })
})

describe('transcriptExceedsMaxBytes', () => {
  it('uses body length', () => {
    expect(transcriptExceedsMaxBytes(null, DEFAULT_TRANSCRIPT_VIEWER_MAX_BYTES + 1, DEFAULT_TRANSCRIPT_VIEWER_MAX_BYTES)).toBe(
      true,
    )
    expect(transcriptExceedsMaxBytes(null, 100, DEFAULT_TRANSCRIPT_VIEWER_MAX_BYTES)).toBe(false)
  })

  it('uses Content-Length when larger than body (stream not fully read)', () => {
    expect(
      transcriptExceedsMaxBytes(String(DEFAULT_TRANSCRIPT_VIEWER_MAX_BYTES + 10), 0, DEFAULT_TRANSCRIPT_VIEWER_MAX_BYTES),
    ).toBe(true)
  })
})

describe('splitTranscriptAroundHighlight', () => {
  it('splits on inclusive-exclusive range', () => {
    const t = 'abcdefghij'
    const p = splitTranscriptAroundHighlight(t, 2, 5)
    expect(p).toEqual({ before: 'ab', highlight: 'cde', after: 'fghij' })
  })

  it('clamps out of range', () => {
    const t = 'ab'
    expect(splitTranscriptAroundHighlight(t, -5, 99)).toEqual({
      before: '',
      highlight: 'ab',
      after: '',
    })
  })

  it('returns null when no offsets', () => {
    expect(splitTranscriptAroundHighlight('hi', null, null)).toBeNull()
  })

  it('returns null for 0–0 window', () => {
    expect(splitTranscriptAroundHighlight('hello', 0, 0)).toBeNull()
  })

  it('swaps inverted range', () => {
    expect(splitTranscriptAroundHighlight('abcde', 4, 1)).toEqual({
      before: 'a',
      highlight: 'bcd',
      after: 'e',
    })
  })
})

describe('buildTranscriptHighlightSegments', () => {
  it('interleaves disjoint highlight spans', () => {
    const t = 'aaaZZZbbbYYYccc'
    const s = buildTranscriptHighlightSegments(t, [
      { charStart: 3, charEnd: 6 },
      { charStart: 9, charEnd: 12 },
    ])
    expect(s).toEqual([
      { type: 'text', text: 'aaa' },
      { type: 'mark', text: 'ZZZ' },
      { type: 'text', text: 'bbb' },
      { type: 'mark', text: 'YYY' },
      { type: 'text', text: 'ccc' },
    ])
  })

  it('merges overlapping ranges into one mark', () => {
    const t = 'abcdefghij'
    const s = buildTranscriptHighlightSegments(t, [
      { charStart: 2, charEnd: 6 },
      { charStart: 4, charEnd: 8 },
    ])
    expect(s).toEqual([
      { type: 'text', text: 'ab' },
      { type: 'mark', text: 'cdefgh' },
      { type: 'text', text: 'ij' },
    ])
  })

  it('returns null when ranges are empty or unusable', () => {
    expect(buildTranscriptHighlightSegments('hi', [])).toBeNull()
    expect(buildTranscriptHighlightSegments('hi', [{ charStart: null, charEnd: null }])).toBeNull()
  })
})

// Item 74's shape (database, 2026-12-12): two voices once carried one name, so the stored text has
// them in one turn line; their labels now differ, and the second voice's words need their own line.
const BODY_74 =
  'SPEAKER_02: Welcome, Maurice.\n' +
  'Maurice Glasman: Lovely to be here. So as a Blue Labour supporter, what matters most? ' +
  'Well, I am not a supporter.\n'
const ENTRIES_74 = [
  { startSec: 0, endSec: 2, text: 'Welcome, Maurice.', speakerLabel: 'SPEAKER_02' },
  { startSec: 2, endSec: 4, text: 'Lovely to be here.', speakerLabel: 'Maurice Glasman' },
  { startSec: 4, endSec: 8, text: 'So as a Blue Labour supporter, what matters most?', speakerLabel: 'SPEAKER_02' },
  { startSec: 8, endSec: 10, text: 'Well, I am not a supporter.', speakerLabel: 'Maurice Glasman' },
]

describe('turnBreaks', () => {
  it("starts a line with the voice's name where the label changes into a segment with no prefix", () => {
    const breaks = turnBreaks(BODY_74, ENTRIES_74)
    expect(breaks).toEqual([
      { at: BODY_74.indexOf(' So as'), text: '\nSPEAKER_02:' },
      { at: BODY_74.indexOf(' Well,'), text: '\nMaurice Glasman:' },
    ])
    expect(applyTurnBreaks(BODY_74, breaks)).toBe(
      'SPEAKER_02: Welcome, Maurice.\n' +
        'Maurice Glasman: Lovely to be here.\n' +
        'SPEAKER_02: So as a Blue Labour supporter, what matters most?\n' +
        'Maurice Glasman: Well, I am not a supporter.\n',
    )
  })

  it('gives a same-label continuation no break (the stored text before the chain)', () => {
    const same = ENTRIES_74.map((e) => ({ ...e, speakerLabel: 'Maurice Glasman' }))
    expect(turnBreaks(BODY_74, same)).toEqual([])
  })

  it('gives no break where the segment already starts its own line', () => {
    const body = 'Ann: Hello.\nBob: Hi there.\n'
    const entries = [
      { startSec: 0, endSec: 1, text: 'Hello.', speakerLabel: 'Ann' },
      { startSec: 1, endSec: 2, text: 'Hi there.', speakerLabel: 'Bob' },
    ]
    expect(turnBreaks(body, entries)).toEqual([])
  })

  it('gives nothing when an entry is not found in order in the text (another variant, a changed body)', () => {
    expect(turnBreaks(BODY_74, [...ENTRIES_74].reverse())).toEqual([])
    expect(turnBreaks('other text', ENTRIES_74)).toEqual([])
  })
})

describe('highlight runs with turn breaks', () => {
  it('keeps each highlight on the same words and adds the names as plain runs', () => {
    const start = BODY_74.indexOf('Blue Labour')
    const runs = buildTranscriptHighlightSegments(BODY_74, [
      { charStart: start, charEnd: start + 'Blue Labour'.length },
    ])!
    const broken = runsWithTurnBreaks(runs, turnBreaks(BODY_74, ENTRIES_74))
    expect(broken.filter((r) => r.type === 'mark').map((r) => r.text)).toEqual(['Blue Labour'])
    expect(broken.map((r) => r.text).join('')).toBe(applyTurnBreaks(BODY_74, turnBreaks(BODY_74, ENTRIES_74)))
  })
})

describe('a prefix shown as its speaker is shown (label_in_text), highlights on the stored body', () => {
  const shownRuns = (
    body: string,
    entries: Parameters<typeof turnBreaks>[1],
    runs: Parameters<typeof runsWithTurnBreaks>[0],
  ) => runsWithTurnBreaks(runs, turnBreaks(body, entries))
  const text = (runs: { text: string }[]) => runs.map((r) => r.text).join('')

  it('parses label_in_text beside the shown speaker_label', () => {
    const got = parseTranscriptSegmentsJson([
      { start: 0, end: 1, text: 'Hi.', speaker_label: 'Tatiana', label_in_text: 'Tatiana Teixeira' },
      { start: 1, end: 2, text: 'Yo.', speaker_label: 'Liam' },
    ])!
    expect(got[0]).toMatchObject({ speakerLabel: 'Tatiana', labelInText: 'Tatiana Teixeira' })
    expect(got[1].labelInText).toBeUndefined()
  })

  it('splitTranscriptAroundHighlight: the quote in a later turn stays on its words, the prefix reads Tatiana:', () => {
    const body = 'Tatiana Teixeira: Hello there friends.\nLiam: The quoted words are here.\n'
    const entries = [
      { text: 'Hello there friends.', speakerLabel: 'Tatiana', labelInText: 'Tatiana Teixeira' },
      { text: 'The quoted words are here.', speakerLabel: 'Liam' },
    ]
    const start = body.indexOf('quoted words')
    const parts = splitTranscriptAroundHighlight(body, start, start + 'quoted words'.length)!
    const runs = shownRuns(body, entries, [
      { type: 'text', text: parts.before },
      { type: 'mark', text: parts.highlight },
      { type: 'text', text: parts.after },
    ])
    expect(runs.filter((r) => r.type === 'mark').map((r) => r.text)).toEqual(['quoted words'])
    expect(text(runs)).toBe('Tatiana: Hello there friends.\nLiam: The quoted words are here.\n')
  })

  it('buildTranscriptHighlightSegments: two ranges after a prefix that gets longer', () => {
    const body = 'Galeotti: Alpha beta gamma.\nLiam: Delta epsilon zeta. Eta theta iota.\n'
    const entries = [
      { text: 'Alpha beta gamma.', speakerLabel: 'Mark Galeotti', labelInText: 'Galeotti' },
      { text: 'Delta epsilon zeta. Eta theta iota.', speakerLabel: 'Liam' },
    ]
    const one = body.indexOf('Delta epsilon')
    const two = body.indexOf('theta iota')
    const runs = shownRuns(
      body,
      entries,
      buildTranscriptHighlightSegments(body, [
        { charStart: one, charEnd: one + 'Delta epsilon'.length },
        { charStart: two, charEnd: two + 'theta iota'.length },
      ])!,
    )
    expect(runs.filter((r) => r.type === 'mark').map((r) => r.text)).toEqual([
      'Delta epsilon',
      'theta iota',
    ])
    expect(text(runs).startsWith('Mark Galeotti: Alpha beta gamma.\n')).toBe(true)
  })

  it('a mark that covers the prefix keeps its words and the shown name replaces the stored one', () => {
    const body = 'Galeotti: Alpha beta.\n'
    const entries = [{ text: 'Alpha beta.', speakerLabel: 'Mark Galeotti', labelInText: 'Galeotti' }]
    const runs = shownRuns(body, entries, [{ type: 'mark', text: body }])
    expect(text(runs)).toBe('Mark Galeotti: Alpha beta.\n')
  })

  it('does not insert a prefix the body holds, in either spelling, and a turn break still goes in', () => {
    const body = 'Tatiana Teixeira: One two.\nThree four.\n'
    const entries = [
      { text: 'One two.', speakerLabel: 'Tatiana', labelInText: 'Tatiana Teixeira' },
      { text: 'Three four.', speakerLabel: 'Liam' },
    ]
    const ops = turnBreaks(body, entries)
    expect(ops.map((o) => o.text)).toEqual(['Tatiana', '\nLiam: '])
    const shown = applyTurnBreaks(body, ops)
    expect(shown).toBe('Tatiana: One two.\n\nLiam: Three four.\n')
    expect(shown.match(/Tatiana:/g)).toHaveLength(1)
    // Shown equals stored (no label_in_text): the prefix in the body is the one, nothing added.
    const same = [
      { text: 'One two.', speakerLabel: 'Tatiana Teixeira' },
      { text: 'Three four.', speakerLabel: 'Tatiana Teixeira' },
    ]
    expect(turnBreaks(body, same)).toEqual([])
  })
})
