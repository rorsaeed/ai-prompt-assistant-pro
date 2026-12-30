import type { Conversation, UniversalPromptData } from '@shared/models'
import { calendarDaysAgo } from '../../history-grouping'

/**
 * The data half of `_HomeDashboardScreenState` — `_loadData`, `_DashboardData`,
 * `_PromptExample`, `_RecentActivityItem`, `_fallbackExamples` and the four
 * file-level helpers.
 *
 * Kept free of React so every ordering, truncation and string rule below is unit
 * testable on its own.
 */

export interface RecentActivityItem {
  id: string
  title: string
  modifiedAt: number
  color: string
  kindLabel: string
}

export interface PromptExample {
  id: string
  title: string
  description: string | null
  prompt: string
  sourceLabel: string
  imageUrl: string | null
  accentColor: string
}

export interface DashboardData {
  recentItems: RecentActivityItem[]
  examples: PromptExample[]
}

/**
 * The dashboard accent set (DESIGN-TOKENS.md §"Dashboard accent set"): one hue per feature
 * and per example. Data, not styling: Home hands a hue to its CSS as `--home-hue`,
 * where every design draws the glyph, the glow, the edge and the source pill in it.
 */
export const ACCENT = {
  violet: '#A78BFA', // design-waiver(colour): a feature hue, data passed to CSS
  cyan: '#22D3EE', // design-waiver(colour): a feature hue, data passed to CSS
  green: '#4ADE80', // design-waiver(colour): a feature hue, data passed to CSS
  amber: '#FBBF24', // design-waiver(colour): a feature hue, data passed to CSS
  pink: '#F472B6', // design-waiver(colour): a feature hue, data passed to CSS
  blue: '#60A5FA', // design-waiver(colour): a feature hue, data passed to CSS
  emerald: '#34D399', // design-waiver(colour): a feature hue, data passed to CSS
  fuchsia: '#E879F9', // design-waiver(colour): a feature hue, data passed to CSS
  orange: '#FB923C' // design-waiver(colour): a feature hue, data passed to CSS
} as const

// ─── File-level helpers ───

/** `_firstNonEmpty`. */
export function firstNonEmpty(values: readonly string[]): string | null {
  for (const value of values) {
    if (value.trim().length > 0) return value
  }
  return null
}

/** `_quote`. Dart's `\s` and JS's cover the same Unicode set. */
export function quote(value: string): string {
  return `"${value.trim().replace(/\s+/g, ' ')}"`
}

/**
 * `_relativeTime`. `Duration.inMinutes` truncates toward zero, so
 * `Math.trunc` is used rather than `Math.floor` — they differ for a timestamp in
 * the future, which lands on "just now" in both languages.
 *
 * From a day out the count is calendar days, not elapsed 24-hour periods, as the history
 * rows count them (`calendarDaysAgo`): something from the morning two days ago is
 * "2 days ago" at any hour today, where the elapsed count called it "yesterday" until the
 * same hour came round.
 */
export function relativeTime(value: number, now: number): string {
  const diffMs = now - value
  const minutes = Math.trunc(diffMs / 60_000)
  if (minutes < 1) return 'just now'
  if (minutes < 60) return `${minutes} min ago`
  const hours = Math.trunc(diffMs / 3_600_000)
  if (hours < 24) return `${hours} hr ago`
  const days = calendarDaysAgo(new Date(value), new Date(now))
  if (days === 1) return 'yesterday'
  if (days < 7) return `${days} days ago`
  const date = new Date(value)
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${date.getFullYear()}-${month}-${day}`
}

// ─── Seeded shuffling ───

/**
 * A 32-bit seeded generator standing in for `dart:math`'s `Random(seed)`.
 *
 * Decision W2-2: the sequence is **not** bit-identical to Dart's multiply-with-
 * carry generator, whose seeding step is a VM native with no published Dart
 * source. That is unobservable here — `_shuffleSeed` is
 * `DateTime.now.millisecondsSinceEpoch`, so neither implementation
 * reproduces an ordering across runs. What is preserved exactly is the
 * structure: the same two seed offsets, `nextInt`'s modulo-with-rejection, and
 * `List.shuffle`'s backward Fisher-Yates.
 */
function seededRandom(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4_294_967_296
  }
}

function nextInt(random: () => number, max: number): number {
  return Math.floor(random() * max)
}

/** `List.shuffle(Random)` — dart:core's backward Fisher-Yates, in place. */
function shuffleInPlace<T>(list: T[], random: () => number): void {
  let length = list.length
  while (length > 1) {
    const pos = nextInt(random, length)
    length -= 1
    const tmp = list[length] as T
    list[length] = list[pos] as T
    list[pos] = tmp
  }
}

/** `_DashboardData.featuredExampleFor`. */
export function featuredExampleFor(data: DashboardData, seed: number): PromptExample {
  const random = seededRandom(seed + 97)
  return data.examples[nextInt(random, data.examples.length)] as PromptExample
}

/** `_DashboardData.shuffledExamples`. */
export function shuffledExamples(data: DashboardData, seed: number): PromptExample[] {
  const list = [...data.examples]
  shuffleInPlace(list, seededRandom(seed + 41))
  return list
}

// ─── Example construction ───

/** `_PromptExample.fromUniversal`. */
export function exampleFromUniversalPrompt(
  prompt: { title: string; description: string | null; prompt: string; images: string[] },
  category: string,
  index: number
): PromptExample {
  return {
    id: `universal_${index}`,
    title: prompt.title,
    description: prompt.description,
    prompt: prompt.prompt,
    sourceLabel: category,
    imageUrl: firstNonEmpty(prompt.images),
    accentColor: ACCENT.blue
  }
}

/** What Home shows until the collection is read, and when it cannot be. */
export const FALLBACK_EXAMPLES: readonly PromptExample[] = [
  {
    id: 'fallback_image',
    title: 'Liquid Motion Abstract',
    description:
      'High contrast fluid dynamics with neon emission and soft reflections.',
    prompt:
      'High-contrast fluid dynamics with neon emission nodes, octane render, reflective black glass, cinematic depth, soft volumetric light.',
    sourceLabel: 'Abstract',
    imageUrl: null,
    accentColor: ACCENT.violet
  },
  {
    id: 'fallback_video',
    title: 'Cinematic Drift',
    description: 'A slow camera move through a futuristic studio environment.',
    prompt:
      'Generate a cinematic tracking shot through a futuristic creative studio, violet and cyan monitor light, calm motion, premium editorial mood.',
    sourceLabel: 'Video',
    imageUrl: null,
    accentColor: ACCENT.cyan
  },
  {
    id: 'fallback_product',
    title: 'Hyper-Complex Circuits',
    description: 'Macro product-style circuit photography with dramatic lighting.',
    prompt:
      'Macro photography of a futuristic motherboard, golden pathways, violet pulsing lights, shallow depth of field, premium product campaign styling.',
    sourceLabel: 'Product',
    imageUrl: null,
    accentColor: ACCENT.amber
  }
]

/** The `snapshot.data ?? …` default a `FutureBuilder` renders while the load is
 * in flight **and** when it fails. There is no separate spinner and
 * no separate error surface — both states are this. */
export const PENDING_DASHBOARD_DATA: DashboardData = {
  recentItems: [],
  examples: [...FALLBACK_EXAMPLES]
}

// ─── Assembly (`_loadData`) ───

function byModifiedAtDesc(a: { modifiedAt: number }, b: { modifiedAt: number }): number {
  return b.modifiedAt - a.modifiedAt
}

/**
 * `Array.prototype.sort` is stable per spec, and Dart's `List.sort` uses a
 * stable insertion sort below 32 elements — which the ten-element merged list
 * always is. PACKAGE-MAP.md:325 suggests adding a type+id tiebreaker to make
 * cross-type ties deterministic; that is deliberately **not** done, because it
 * would reorder the list relative to the original rather than reproduce it.
 */
export function buildDashboardData(input: {
  conversations: readonly Conversation[]
  universalData: UniversalPromptData
}): DashboardData {
  const conversations = [...input.conversations].sort(byModifiedAtDesc)

  const examples: PromptExample[] = []
  let universalIndex = 0
  for (const [category, prompts] of Object.entries(input.universalData.groups)) {
    for (const prompt of prompts.slice(0, 4)) {
      if (prompt.prompt.trim().length === 0) continue
      examples.push(exampleFromUniversalPrompt(prompt, category, universalIndex++))
    }
  }

  const recent: RecentActivityItem[] = [
    ...conversations.slice(0, 5).map(
      (conversation): RecentActivityItem => ({
        id: conversation.id,
        title: conversation.title,
        modifiedAt: conversation.modifiedAt,
        color: ACCENT.violet,
        kindLabel: 'Chat'
      })
    )
  ]

  return {
    recentItems: recent,
    examples: examples.length === 0 ? [...FALLBACK_EXAMPLES] : examples
  }
}
