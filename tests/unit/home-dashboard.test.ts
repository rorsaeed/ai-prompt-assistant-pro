import { describe, expect, it, vi } from 'vitest'
import type { Conversation, UniversalPromptData } from '../../src/shared/models'
import {
  ACCENT,
  buildDashboardData,
  FALLBACK_EXAMPLES,
  featuredExampleFor,
  firstNonEmpty,
  PENDING_DASHBOARD_DATA,
  quote,
  relativeTime,
  shuffledExamples
} from '../../src/renderer/src/components/home/dashboard-data'
import { UniversalPromptStore } from '../../src/main/universal-prompts'

vi.mock('electron', () => ({ app: { getAppPath: () => process.cwd() } }))

/**
 * The data half of the Home dashboard: `_loadData`, `_DashboardData`, the two
 * `_PromptExample` factories and the four file-level helpers, plus the bundled
 * universal-prompt catalog loader they consume.
 */

const EMPTY_UNIVERSAL: UniversalPromptData = {
  title: 'Universal Prompts',
  description: '',
  totalPrompts: 0,
  groups: {}
}

function conversation(id: string, modifiedAt: number): Conversation {
  return { id, folderId: null, title: `conv ${id}`, createdAt: 0, modifiedAt, pinned: false }
}

describe('_relativeTime (home_dashboard_screen.dart:1725-1734)', () => {
  const now = Date.UTC(2026, 7, 8, 12, 0, 0)

  it('covers every branch in order', () => {
    expect(relativeTime(now - 30_000, now)).toBe('just now')
    expect(relativeTime(now - 60_000, now)).toBe('1 min ago')
    expect(relativeTime(now - 59 * 60_000, now)).toBe('59 min ago')
    expect(relativeTime(now - 60 * 60_000, now)).toBe('1 hr ago')
    expect(relativeTime(now - 23 * 3_600_000, now)).toBe('23 hr ago')
    expect(relativeTime(now - 24 * 3_600_000, now)).toBe('yesterday')
    expect(relativeTime(now - 36 * 3_600_000, now)).toBe('yesterday')
    expect(relativeTime(now - 2 * 86_400_000, now)).toBe('2 days ago')
    expect(relativeTime(now - 6 * 86_400_000, now)).toBe('6 days ago')
  })

  it('counts calendar days from a day out, not elapsed 24-hour periods', () => {
    // Read at noon. 13:00 two days ago is 47 hours back: one elapsed day, but two dates
    // ago, and the history rows beside it say "2 days ago" for the same instant.
    expect(relativeTime(now - 47 * 3_600_000, now)).toBe('2 days ago')
    // 23:00 on the 1st, read at 01:00 on the 8th: 6 days and 2 hours elapsed, 7 dates ago.
    const early = new Date(2026, 7, 8, 1, 0, 0).getTime()
    expect(relativeTime(new Date(2026, 7, 1, 23, 0, 0).getTime(), early)).toBe('2026-08-01')
    // 00:30 on the 2nd is six dates before the 8th whatever the hour it is read.
    expect(relativeTime(new Date(2026, 7, 2, 0, 30, 0).getTime(), early)).toBe('6 days ago')
    // Under a day is still counted in hours, across midnight too.
    expect(relativeTime(new Date(2026, 7, 7, 23, 0, 0).getTime(), early)).toBe('2 hr ago')
  })

  it('falls back to a zero-padded local date from seven days out', () => {
    expect(relativeTime(Date.UTC(2026, 0, 3), now)).toBe('2026-01-03')
    expect(relativeTime(Date.UTC(2025, 10, 30), now)).toBe('2025-11-30')
  })

  it('reports a future timestamp as "just now" — Duration truncates toward zero', () => {
    expect(relativeTime(now + 10 * 60_000, now)).toBe('just now')
  })
})

describe('helpers', () => {
  it('_quote collapses all whitespace runs and wraps in double quotes', () => {
    expect(quote('  a\n\n  b\tc  ')).toBe('"a b c"')
    // U+00A0 and U+3000 are in \s for both Dart and JS.
    expect(quote('a 　b')).toBe('"a b"')
  })

  it('_firstNonEmpty skips blank-only strings', () => {
    expect(firstNonEmpty(['', '   ', 'x'])).toBe('x')
    expect(firstNonEmpty(['', '  '])).toBeNull()
  })
})

describe('_loadData assembly', () => {
  it('takes four prompts per universal group and numbers only the kept ones', () => {
    const data = buildDashboardData({
      conversations: [],
      universalData: {
        title: 't',
        description: 'd',
        totalPrompts: 7,
        groups: {
          Creative: [
            { title: 'c0', description: null, prompt: '  ', images: [], originalCategory: null, author: null, sourceUrl: null },
            { title: 'c1', description: null, prompt: 'p1', images: [], originalCategory: null, author: null, sourceUrl: null },
            { title: 'c2', description: 'own', prompt: 'p2', images: [], originalCategory: null, author: null, sourceUrl: null },
            { title: 'c3', description: null, prompt: 'p3', images: [], originalCategory: null, author: null, sourceUrl: null },
            { title: 'c4', description: null, prompt: 'p4', images: [], originalCategory: null, author: null, sourceUrl: null },
            { title: 'c5', description: null, prompt: 'p5', images: [], originalCategory: null, author: null, sourceUrl: null }
          ],
          Photography: [
            { title: 'g0', description: null, prompt: 'q0', images: ['', 'u'], originalCategory: null, author: null, sourceUrl: null }
          ]
        }
      }
    })
    // Four are taken from the first group, one of which is blank and dropped.
    expect(data.examples.map((e) => e.title)).toEqual(['c1', 'c2', 'c3', 'g0'])
    expect(data.examples.map((e) => e.id)).toEqual([
      'universal_0',
      'universal_1',
      'universal_2',
      'universal_3'
    ])
    expect(data.examples[0]?.description).toBeNull()
    expect(data.examples[1]?.description).toBe('own')
    expect(data.examples[3]?.imageUrl).toBe('u')
    expect(data.examples[3]?.sourceLabel).toBe('Photography')
    expect(data.examples[3]?.accentColor).toBe(ACCENT.blue)
  })

  it('falls back to the three built-in examples when nothing else exists', () => {
    const data = buildDashboardData({
      conversations: [],
      universalData: EMPTY_UNIVERSAL
    })
    expect(data.examples).toEqual(FALLBACK_EXAMPLES)
    expect(data.examples.map((e) => e.title)).toEqual([
      'Liquid Motion Abstract',
      'Cinematic Drift',
      'Hyper-Complex Circuits'
    ])
  })

  it('orders recent conversations by modifiedAt, not by the pinned order', () => {
    const data = buildDashboardData({
      // Arrives in the DB's pinned/sort_order/recency order, not recency order.
      conversations: [
        conversation('pinned-old', 1),
        conversation('a', 900),
        conversation('b', 800),
        conversation('c', 700),
        conversation('d', 600)
      ],
      universalData: EMPTY_UNIVERSAL
    })
    expect(data.recentItems.map((r) => r.id)).toEqual(['a', 'b', 'c', 'd', 'pinned-old'])
  })
})

describe('shuffling', () => {
  const data = buildDashboardData({
    conversations: [],
    universalData: {
      title: 't',
      description: '',
      totalPrompts: 0,
      groups: {
        A: Array.from({ length: 4 }, (_, i) => ({
          title: `a${i}`,
          description: null,
          prompt: `pa${i}`,
          images: [],
          originalCategory: null, author: null, sourceUrl: null
        })),
        B: Array.from({ length: 4 }, (_, i) => ({
          title: `b${i}`,
          description: null,
          prompt: `pb${i}`,
          images: [],
          originalCategory: null, author: null, sourceUrl: null
        }))
      }
    }
  })

  it('is deterministic for a given seed and picks from the full example list', () => {
    expect(featuredExampleFor(data, 12_345)).toEqual(featuredExampleFor(data, 12_345))
    expect(shuffledExamples(data, 12_345)).toEqual(shuffledExamples(data, 12_345))
    expect(data.examples).toContainEqual(featuredExampleFor(data, 12_345))
  })

  it('is a permutation, never a filter', () => {
    const shuffled = shuffledExamples(data, 77)
    expect(shuffled).toHaveLength(data.examples.length)
    expect([...shuffled].sort((a, b) => a.id.localeCompare(b.id))).toEqual(
      [...data.examples].sort((a, b) => a.id.localeCompare(b.id))
    )
  })

  it('leaves the source list untouched', () => {
    const before = [...data.examples]
    shuffledExamples(data, 5)
    expect(data.examples).toEqual(before)
  })

  it('reshuffles when the seed advances, as the Shuffle button does', () => {
    const orderings = new Set(
      Array.from({ length: 12 }, (_, i) =>
        shuffledExamples(data, 1000 + i)
          .map((e) => e.id)
          .join(',')
      )
    )
    expect(orderings.size).toBeGreaterThan(1)
  })
})

describe('the pending / failed load state', () => {
  it('is the fallback examples and an empty Recent list', () => {
    expect(PENDING_DASHBOARD_DATA.recentItems).toEqual([])
    expect(PENDING_DASHBOARD_DATA.examples).toEqual(FALLBACK_EXAMPLES)
  })
})

describe('UniversalPromptStore (loadUniversalPrompts)', () => {
  it('reads the bundled catalog and reports the metadata the asset carries', () => {
    const data = new UniversalPromptStore().load()
    expect(data.title).toBe('Universal Prompts Collection')
    expect(data.totalPrompts).toBe(1526)
    expect(Object.keys(data.groups)).toHaveLength(15)
    expect(Object.keys(data.groups)[0]).toBe('Creative & Artistic')
    const total = Object.values(data.groups).reduce((sum, list) => sum + list.length, 0)
    expect(total).toBe(1526)
  })

  it('filters shields.io badge images out at parse time', () => {
    const data = new UniversalPromptStore().load()
    const images = Object.values(data.groups).flatMap((group) =>
      group.flatMap((prompt) => prompt.images)
    )
    expect(images.length).toBeGreaterThan(0)
    expect(images.some((url) => url.includes('img.shields.io'))).toBe(false)
  })

  it("keeps every prompt's author, and its page when there is one", () => {
    const prompts = Object.values(new UniversalPromptStore().load().groups).flat()
    expect(prompts.filter((prompt) => prompt.author === null)).toEqual([])
    const pages = prompts.map((prompt) => prompt.sourceUrl).filter((url) => url !== null)
    expect(pages.length).toBeGreaterThan(1500)
    expect(pages.every((url) => /^https?:\/\//.test(url))).toBe(true)
  })

  it('gives Home a non-empty example set from the real asset', () => {
    const data = buildDashboardData({
      conversations: [],
      universalData: new UniversalPromptStore().load()
    })
    // 15 groups × up to 4 prompts each, minus any with a blank prompt.
    expect(data.examples.length).toBeGreaterThan(50)
    expect(data.examples.length).toBeLessThanOrEqual(60)
    expect(data.examples).not.toEqual(FALLBACK_EXAMPLES)
    expect(data.examples.every((e) => e.prompt.trim().length > 0)).toBe(true)
  })
})
