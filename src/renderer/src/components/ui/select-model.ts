import type { ReactNode } from 'react'
import { foldedTerms, matchesAllTerms } from '../../text-fold'

/**
 * The pure rules of the kit `Select`: its options' runs under group headings, the search
 * filter, which lists search, and the highlighted parts of a label. `Select.tsx` draws them.
 */

/** One choice of a kit `Select`. */
export interface SelectOption {
  /** What `onValueChange` receives. Any string, the empty string included. */
  readonly value: string
  /** The row's text, and what the closed control shows while this option is chosen. */
  readonly label: string
  /** A second, smaller line under the label (also searched). */
  readonly hint?: string
  /** A 16px glyph before the label, also shown in the closed control. */
  readonly icon?: ReactNode
  /** A short tag at the end of the row ("Preview", "set key"). */
  readonly badge?: string
  /** Shown, but cannot be chosen. */
  readonly disabled?: boolean
  /** Why it cannot be chosen: the row's hint line while it is disabled. */
  readonly disabledReason?: string
  /** A heading the option sits under; consecutive options with the same group share one. */
  readonly group?: string
  readonly testId?: string
}

/** Above this many options a `searchable="auto"` list has a search field. */
export const SELECT_SEARCH_THRESHOLD = 8

/** Options in runs: each run is the consecutive options that share a group, in their order. */
export interface SelectOptionRun {
  readonly group: string | undefined
  readonly options: readonly SelectOption[]
}

export function selectOptionRuns(options: readonly SelectOption[]): SelectOptionRun[] {
  const runs: { group: string | undefined; options: SelectOption[] }[] = []
  for (const option of options) {
    const last = runs.at(-1)
    if (last !== undefined && last.group === option.group) last.options.push(option)
    else runs.push({ group: option.group, options: [option] })
  }
  return runs
}

/** Whether the list has a search field: `true`, `false`, or `'auto'` by the option count. */
export function isSelectSearchable(searchable: boolean | 'auto', count: number): boolean {
  return searchable === 'auto' ? count > SELECT_SEARCH_THRESHOLD : searchable
}

/**
 * The options a query keeps: every word of it must be in the option's label, hint, group or badge,
 * with case, Arabic's marks, the hamza on alef and the article set aside (`text-fold.ts`, the
 * Settings page's search). An empty query keeps every option, in its order; a query puts each
 * group's choosable matches before its disabled ones.
 */
export function filterSelectOptions(options: readonly SelectOption[], query: string): SelectOption[] {
  const terms = foldedTerms(query)
  if (terms.length === 0) return [...options]
  const kept = options.filter((option) =>
    matchesAllTerms(terms, [option.label, option.hint ?? '', option.group ?? '', option.badge ?? ''])
  )
  // The first match is highlighted as the query is typed, so Enter takes it: within each run, the
  // matches that can be chosen come before the disabled ones, which the keyboard may still reach.
  return selectOptionRuns(kept).flatMap((run) => [
    ...run.options.filter((option) => option.disabled !== true),
    ...run.options.filter((option) => option.disabled === true)
  ])
}

/** A label cut into the parts a query matched and the parts it did not. */
export interface HighlightPart {
  readonly text: string
  readonly match: boolean
}

/**
 * The parts of `text` that the query's words match, case aside. A word matched only through
 * folding (an Arabic mark, a hamza) is found by the filter but not highlighted.
 */
export function highlightParts(text: string, query: string): HighlightPart[] {
  const lower = text.toLocaleLowerCase()
  const terms = query
    .toLocaleLowerCase()
    .split(/\s+/)
    .filter((term) => term.length > 0)
  if (terms.length === 0 || lower.length !== text.length) return [{ text, match: false }]
  const marked = new Array<boolean>(text.length).fill(false)
  for (const term of terms) {
    let from = lower.indexOf(term)
    while (from !== -1) {
      marked.fill(true, from, from + term.length)
      from = lower.indexOf(term, from + term.length)
    }
  }
  const parts: HighlightPart[] = []
  let start = 0
  for (let index = 1; index <= text.length; index += 1) {
    if (index === text.length || marked[index] !== marked[start]) {
      parts.push({ text: text.slice(start, index), match: marked[start] === true })
      start = index
    }
  }
  return parts.length > 0 ? parts : [{ text, match: false }]
}

/** The option a value names, or undefined when the list has none with that value. */
export function selectedSelectOption(options: readonly SelectOption[], value: string): SelectOption | undefined {
  return options.find((option) => option.value === value)
}
