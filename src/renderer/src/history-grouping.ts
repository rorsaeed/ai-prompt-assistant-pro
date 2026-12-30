import { systemClock } from '@shared/clock'

export type HistoryBucket =
  | 'pinned'
  | 'today'
  | 'yesterday'
  | 'previous7Days'
  | 'previous30Days'
  | 'older'

const BUCKET_ORDER: readonly HistoryBucket[] = [
  'pinned',
  'today',
  'yesterday',
  'previous7Days',
  'previous30Days',
  'older'
]

/**
 * Which bucket an item belongs to. `now` is injectable so callers — and tests —
 * are not at the mercy of the wall clock.
 */
export function bucketFor(
  when: Date,
  options: { now?: Date; pinned?: boolean } = {}
): HistoryBucket {
  if (options.pinned === true) return 'pinned'

  const reference = options.now ?? systemClock.now()
  const days = calendarDaysAgo(when, reference)

  // A clock skew or a future timestamp reads as today rather than falling
  // through to "Older", which would look like data loss.
  if (days <= 0) return 'today'
  if (days === 1) return 'yesterday'
  if (days < 7) return 'previous7Days'
  if (days < 30) return 'previous30Days'
  return 'older'
}

export function labelFor(bucket: HistoryBucket): string {
  switch (bucket) {
    case 'pinned':
      return 'Pinned'
    case 'today':
      return 'Today'
    case 'yesterday':
      return 'Yesterday'
    case 'previous7Days':
      return 'Previous 7 days'
    case 'previous30Days':
      return 'Previous 30 days'
    case 'older':
      return 'Older'
  }
}

/**
 * Groups `items` into buckets, preserving the incoming order within each and
 * dropping buckets that end up empty. Bucket order follows the enum, so Pinned
 * leads and Older trails.
 */
export function groupByBucket<T>(
  items: readonly T[],
  spec: {
    timestamp: (item: T) => Date
    isPinned: (item: T) => boolean
    now?: Date
  }
): { bucket: HistoryBucket; items: T[] }[] {
  const grouped = new Map<HistoryBucket, T[]>()
  for (const item of items) {
    const bucket = bucketFor(spec.timestamp(item), {
      now: spec.now,
      pinned: spec.isPinned(item)
    })
    const existing = grouped.get(bucket)
    if (existing) existing.push(item)
    else grouped.set(bucket, [item])
  }
  return BUCKET_ORDER.filter((b) => grouped.has(b)).map((bucket) => ({
    bucket,
    items: grouped.get(bucket)!
  }))
}

export interface HighlightSpan {
  text: string
  match: boolean
}

/**
 * Splits `text` into spans so the matched substrings stand out. Returns a single
 * unmatched span when there is nothing to highlight, so callers can use this
 * unconditionally.
 */
export function highlightSpans(text: string, query: string | null): HighlightSpan[] {
  if (query === null || query.length === 0) return [{ text, match: false }]

  const haystack = text.toLowerCase()
  const needle = query.toLowerCase()
  const spans: HighlightSpan[] = []
  let start = 0

  for (;;) {
    const index = haystack.indexOf(needle, start)
    if (index < 0) break
    if (index > start) spans.push({ text: text.slice(start, index), match: false })
    spans.push({ text: text.slice(index, index + needle.length), match: true })
    start = index + needle.length
  }

  if (spans.length === 0) return [{ text, match: false }]
  if (start < text.length) spans.push({ text: text.slice(start), match: false })
  return spans
}

export type HistoryDensity = 'comfortable' | 'compact'

export function densityFromConfig(value: string): HistoryDensity {
  return value === 'compact' ? 'compact' : 'comfortable'
}

export function showsSubtitle(density: HistoryDensity): boolean {
  return density === 'comfortable'
}

export type HistoryViewMode = 'folders' | 'recent'

export function viewModeFromConfig(value: string): HistoryViewMode {
  return value === 'recent' ? 'recent' : 'folders'
}

/**
 * Whole calendar days between two instants, in local time. Positive when
 * `date` is in the past. Midnight-anchored, so it is immune to the DST hour.
 */
export function calendarDaysAgo(date: Date, now: Date): number {
  const day = Date.UTC(date.getFullYear(), date.getMonth(), date.getDate())
  const today = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate())
  return Math.round((today - day) / 86_400_000)
}

/**
 * `ConversationTree._formatDate`.
 *
 * **D-31 / D-7 fixed.** The original buckets on
 * `DateTime.now.difference(date).inDays`, which counts elapsed 24-hour
 * periods rather than calendar days: an item written yesterday at 23:00 and
 * read today at 01:00 is two hours old, so `inDays == 0` and the row renders
 * `Today 23:00` — a timestamp twenty-two hours in the apparent future. The same
 * skew makes "2 days ago" appear on a row from yesterday morning.
 *
 * Buckets are calendar days now, computed by `calendarDaysAgo`, so "Today"
 * means today's date and "Yesterday" means yesterday's. `bucketFor` above
 * already worked this way, which is why the sidebar's group header and its rows
 * used to disagree.
 *
 * A date in the future (clock skew, a bad import) reads as Today, matching
 * `bucketFor`'s clamp rather than rendering `-1 days ago`.
 */
export function formatConversationDate(
  date: Date,
  now: Date = systemClock.now()
): string {
  const inDays = calendarDaysAgo(date, now)

  if (inDays <= 0) {
    const hh = String(date.getHours()).padStart(2, '0')
    const mm = String(date.getMinutes()).padStart(2, '0')
    return `Today ${hh}:${mm}`
  }
  if (inDays === 1) return 'Yesterday'
  if (inDays < 7) return `${inDays} days ago`
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${date.getFullYear()}-${month}-${day}`
}
