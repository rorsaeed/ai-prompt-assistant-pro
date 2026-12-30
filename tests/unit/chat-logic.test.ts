import { describe, expect, it } from 'vitest'
import type { UiMessage } from '@shared/models'
import {
  buildCompatibilityWarning,
  examplePreviewText,
  inputSide,
  messagesForRequest,
  resolveSystemPrompt,
  typesAcceptMedia
} from '../../src/renderer/src/components/chat/send'
import { splitByCodeBlocks } from '../../src/renderer/src/components/chat/Markdown'
import {
  bucketFor,
  formatConversationDate,
  groupByBucket,
  highlightSpans,
  labelFor
} from '../../src/renderer/src/history-grouping'
import { trimAroundMatch } from '../../src/renderer/src/stores/history'
import { relativeTime } from '../../src/renderer/src/components/dialogs/CommandPalette'
import { FROZEN_INSTANT, daysBefore, hoursBefore } from '../fixtures/clock'

describe('type compatibility', () => {
  it('reads the input side of a type code', () => {
    expect(inputSide('IT2V')).toBe('IT')
    expect(inputSide('T2I')).toBe('T')
    expect(inputSide('A2T')).toBe('A')
    expect(inputSide('WEIRD')).toBe('WEIRD')
  })

  it('detects which media letters a type set accepts', () => {
    expect(typesAcceptMedia(['I2I', 'T2V'], 'I')).toBe(true)
    expect(typesAcceptMedia(['T2I', 'T2V'], 'I')).toBe(false)
    expect(typesAcceptMedia(['VT2V'], 'V')).toBe(true)
  })

  it('warns when a video is attached to a non-video prompt', () => {
    expect(
      buildCompatibilityWarning({
        promptName: 'Text Only',
        types: ['T2I'],
        hasImages: false,
        hasVideos: true,
        hasText: true
      })
    ).toBe(
      '⚠ The selected prompt "Text Only" is not designed for video attachments. Results may be unexpected.'
    )
  })

  it('warns when an image is attached to a text-only prompt', () => {
    expect(
      buildCompatibilityWarning({
        promptName: 'Text Only',
        types: ['T2V'],
        hasImages: true,
        hasVideos: false,
        hasText: true
      })
    ).toContain('is not designed for image attachments')
  })

  it('warns when a media+text prompt is missing the text', () => {
    expect(
      buildCompatibilityWarning({
        promptName: 'Pairing',
        types: ['IT2V'],
        hasImages: true,
        hasVideos: false,
        hasText: false
      })
    ).toContain('works best with both an attachment and a text instruction')
  })

  it('stays silent when everything lines up', () => {
    expect(
      buildCompatibilityWarning({
        promptName: 'Fine',
        types: ['I2V'],
        hasImages: true,
        hasVideos: false,
        hasText: false
      })
    ).toBeNull()
  })
})

describe('resolveSystemPrompt', () => {
  const promptsByCategory = {
    'Prompt Modes': {
      T2I: 'mode-t2i',
      T2V: 'mode-t2v',
      I2I: 'mode-i2i',
      I2V: 'mode-i2v',
      V2I: 'mode-v2i',
      V2V: 'mode-v2v'
    }
  }

  const resolve = (spec: {
    hasImage: boolean
    hasVideo: boolean
    outputType: string
  }): string =>
    resolveSystemPrompt({
      autoSystemPrompt: true,
      currentPromptContent: 'manual',
      promptsByCategory,
      generationOutputType: spec.outputType,
      hasImage: spec.hasImage,
      hasVideo: spec.hasVideo
    })

  it('walks the full mode matrix', () => {
    expect(resolve({ hasImage: false, hasVideo: true, outputType: 'video' })).toBe('mode-v2v')
    expect(resolve({ hasImage: false, hasVideo: true, outputType: 'image' })).toBe('mode-v2i')
    expect(resolve({ hasImage: true, hasVideo: false, outputType: 'video' })).toBe('mode-i2v')
    expect(resolve({ hasImage: true, hasVideo: false, outputType: 'image' })).toBe('mode-i2i')
    expect(resolve({ hasImage: false, hasVideo: false, outputType: 'video' })).toBe('mode-t2v')
    expect(resolve({ hasImage: false, hasVideo: false, outputType: 'image' })).toBe('mode-t2i')
  })

  it('returns the manual prompt when auto is off', () => {
    expect(
      resolveSystemPrompt({
        autoSystemPrompt: false,
        currentPromptContent: 'manual',
        promptsByCategory,
        generationOutputType: 'video',
        hasImage: true,
        hasVideo: false
      })
    ).toBe('manual')
  })

  it('keeps the manual prompt when the mode it needs is not there', () => {
    expect(
      resolveSystemPrompt({
        autoSystemPrompt: true,
        currentPromptContent: 'manual',
        promptsByCategory: {},
        generationOutputType: 'image',
        hasImage: false,
        hasVideo: false
      })
    ).toBe('manual')
  })
})

describe('messagesForRequest', () => {
  const make = (content: string): UiMessage => ({
    id: content,
    role: 'system',
    content,
    displayContent: content
  })

  it('drops inline warning bubbles from the payload', () => {
    const messages: UiMessage[] = [
      { id: 'u', role: 'user', content: 'hi', displayContent: 'hi' },
      { id: 'w', role: 'assistant', content: '⚠ warn', displayContent: '⚠ warn', model: '⚠ Warning' },
      { id: 'a', role: 'assistant', content: 'answer', displayContent: 'answer', model: 'gpt' }
    ]
    const result = messagesForRequest(messages, 'sys', make)
    expect(result.map((m) => m.id)).toEqual(['sys', 'u', 'a'])
  })

  it('omits the system turn entirely when the prompt is blank', () => {
    const messages: UiMessage[] = [
      { id: 'u', role: 'user', content: 'hi', displayContent: 'hi' }
    ]
    expect(messagesForRequest(messages, '   ', make).map((m) => m.id)).toEqual(['u'])
  })
})

describe('splitByCodeBlocks', () => {
  it('returns one markdown segment when there is no fence', () => {
    expect(splitByCodeBlocks('plain text')).toEqual([
      { type: 'markdown', content: 'plain text' }
    ])
  })

  it('splits prose, code and trailing prose', () => {
    const segments = splitByCodeBlocks('before\n```ts\nconst a = 1\n```\nafter')
    expect(segments).toHaveLength(3)
    expect(segments[0]).toEqual({ type: 'markdown', content: 'before\n' })
    expect(segments[1]).toEqual({ type: 'codeBlock', content: 'const a = 1\n', language: 'ts' })
    expect(segments[2]).toEqual({ type: 'markdown', content: '\nafter' })
  })

  it('reports a fence with no language as null', () => {
    const segments = splitByCodeBlocks('```\nx\n```')
    expect(segments[0]).toEqual({ type: 'codeBlock', content: 'x\n', language: null })
  })
})

describe('history bucketing', () => {
  it('buckets by calendar day against the frozen instant', () => {
    expect(bucketFor(hoursBefore(2), { now: FROZEN_INSTANT })).toBe('today')
    expect(bucketFor(daysBefore(1), { now: FROZEN_INSTANT })).toBe('yesterday')
    expect(bucketFor(daysBefore(3), { now: FROZEN_INSTANT })).toBe('previous7Days')
    expect(bucketFor(daysBefore(10), { now: FROZEN_INSTANT })).toBe('previous30Days')
    expect(bucketFor(daysBefore(400), { now: FROZEN_INSTANT })).toBe('older')
  })

  it('treats pinned as its own bucket regardless of age', () => {
    expect(bucketFor(daysBefore(400), { now: FROZEN_INSTANT, pinned: true })).toBe('pinned')
  })

  it('reads a future timestamp as today rather than Older', () => {
    const future = new Date(FROZEN_INSTANT.getTime() + 86_400_000)
    expect(bucketFor(future, { now: FROZEN_INSTANT })).toBe('today')
  })

  it('labels every bucket', () => {
    expect(labelFor('pinned')).toBe('Pinned')
    expect(labelFor('previous7Days')).toBe('Previous 7 days')
    expect(labelFor('previous30Days')).toBe('Previous 30 days')
  })

  it('groups in enum order and drops empty buckets', () => {
    const items = [
      { at: daysBefore(10), pinned: false },
      { at: hoursBefore(1), pinned: false },
      { at: daysBefore(400), pinned: true }
    ]
    const groups = groupByBucket(items, {
      timestamp: (i) => i.at,
      isPinned: (i) => i.pinned,
      now: FROZEN_INSTANT
    })
    expect(groups.map((g) => g.bucket)).toEqual(['pinned', 'today', 'previous30Days'])
  })
})

describe('formatConversationDate', () => {
  it('buckets by calendar day', () => {
    expect(formatConversationDate(hoursBefore(25), FROZEN_INSTANT)).toBe('Yesterday')
    expect(formatConversationDate(hoursBefore(2), FROZEN_INSTANT)).toMatch(
      /^Today \d\d:\d\d$/
    )
    expect(formatConversationDate(daysBefore(3), FROZEN_INSTANT)).toBe('3 days ago')
    expect(formatConversationDate(daysBefore(40), FROZEN_INSTANT)).toMatch(
      /^\d{4}-\d\d-\d\d$/
    )
  })

  /**
   * The original buckets on
   * `now.difference(date).inDays` — elapsed 24-hour periods — so a row written
   * yesterday at 23:00 and read today at 01:00 is two hours old, lands in
   * `inDays == 0`, and renders `Today 23:00`: a timestamp twenty-two hours in
   * the apparent future. `hoursBefore(23)` used to assert exactly that.
   *
   * The clock comes from the seam, not a faked global `Date`.
   */
  it('D-31: yesterday 23:00 read at today 01:00 is Yesterday, not a future Today', () => {
    const readAt = new Date('2026-08-08T01:00:00.000Z')
    const writtenAt = new Date('2026-08-07T23:00:00.000Z')

    expect(readAt.getTime() - writtenAt.getTime()).toBeLessThan(86_400_000)
    expect(formatConversationDate(writtenAt, readAt)).toBe('Yesterday')
    // The row and the group header it sits under now agree.
    expect(labelFor(bucketFor(writtenAt, { now: readAt }))).toBe('Yesterday')
  })

  it('a timestamp in the future reads as Today rather than "-1 days ago"', () => {
    const readAt = new Date('2026-08-08T01:00:00.000Z')
    expect(formatConversationDate(new Date('2026-08-09T09:00:00.000Z'), readAt)).toBe(
      'Today 09:00'
    )
  })

  it('counts calendar days across a DST-style hour, not 24h multiples', () => {
    // 2026-08-06 00:30 read at 2026-08-08 23:30 is 71 hours — two whole days by
    // elapsed time, three by the calendar.
    expect(
      formatConversationDate(
        new Date('2026-08-06T00:30:00.000Z'),
        new Date('2026-08-08T23:30:00.000Z')
      )
    ).toBe('2 days ago')
  })
})

describe('relativeTime', () => {
  it('matches the palette subtitle wording', () => {
    expect(relativeTime(hoursBefore(1), FROZEN_INSTANT)).toBe('today')
    expect(relativeTime(daysBefore(1), FROZEN_INSTANT)).toBe('yesterday')
    expect(relativeTime(daysBefore(4), FROZEN_INSTANT)).toBe('4d ago')
    expect(relativeTime(daysBefore(14), FROZEN_INSTANT)).toBe('2w ago')
    expect(relativeTime(daysBefore(90), FROZEN_INSTANT)).toBe('3mo ago')
    expect(relativeTime(daysBefore(800), FROZEN_INSTANT)).toBe('2y ago')
  })
})

describe('highlightSpans', () => {
  it('returns one plain span with no query', () => {
    expect(highlightSpans('abc', null)).toEqual([{ text: 'abc', match: false }])
  })

  it('splits around every case-insensitive match', () => {
    expect(highlightSpans('Needle in a needle stack', 'needle')).toEqual([
      { text: 'Needle', match: true },
      { text: ' in a ', match: false },
      { text: 'needle', match: true },
      { text: ' stack', match: false }
    ])
  })

  it('returns the whole string when nothing matches', () => {
    expect(highlightSpans('abc', 'zzz')).toEqual([{ text: 'abc', match: false }])
  })
})

describe('trimAroundMatch', () => {
  it('leaves a short snippet alone', () => {
    expect(trimAroundMatch('short text', 'text')).toBe('short text')
  })

  it('centres a window on the first hit and marks both elisions', () => {
    const text = `${'a '.repeat(200)}TARGET${' b'.repeat(200)}`
    const trimmed = trimAroundMatch(text, 'target')
    expect(trimmed).toContain('TARGET')
    expect(trimmed.startsWith('…')).toBe(true)
    expect(trimmed.endsWith('…')).toBe(true)
    expect(trimmed.length).toBeLessThan(130)
  })

  it('collapses whitespace', () => {
    expect(trimAroundMatch('a \n\t b', 'a')).toBe('a b')
  })
})

describe('examplePreviewText', () => {
  it('collapses whitespace and ellipsises past the cap', () => {
    expect(examplePreviewText('a\n  b')).toBe('a b')
    const long = 'x'.repeat(100)
    const preview = examplePreviewText(long)
    expect(preview).toHaveLength(56)
    expect(preview.endsWith('…')).toBe(true)
  })
})
