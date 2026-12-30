import { foldedTerms, foldText } from '@/text-fold'

// ─── Marked text ─────────────────────────────────────────────────────────

export interface TextPart {
  readonly text: string
  readonly marked: boolean
}

/**
 * `text` cut into parts, the ones a search word matched marked. Matched as the search compares (folded: case,
 * Arabic's marks, the alef's hamza), then mapped back to the characters as written.
 */
export function markedParts(text: string, query: string): TextPart[] {
  const terms = foldedTerms(query)
  if (terms.length === 0 || text.length === 0) return [{ text, marked: false }]
  // The folded text, and for each of its characters the index of the written character it came from.
  let folded = ''
  const from: number[] = []
  const characters = Array.from(text)
  let at = 0
  for (const character of characters) {
    const piece = foldText(character)
    for (let index = 0; index < piece.length; index += 1) from.push(at)
    folded += piece
    at += character.length
  }
  const marks = new Array<boolean>(text.length).fill(false)
  for (const term of terms) {
    const needle = folded.includes(term) ? term : term.startsWith('ال') && term.length > 3 ? term.slice(2) : term
    let start = folded.indexOf(needle)
    while (start >= 0 && needle.length > 0) {
      const first = from[start] ?? 0
      const lastFolded = start + needle.length - 1
      const lastWritten = from[lastFolded] ?? first
      const end = lastWritten + (characters.length > 0 ? lengthAt(text, lastWritten) : 1)
      for (let index = first; index < end && index < marks.length; index += 1) marks[index] = true
      start = folded.indexOf(needle, start + needle.length)
    }
  }
  const parts: TextPart[] = []
  let current = ''
  let currentMarked = marks[0] ?? false
  for (let index = 0; index < text.length; index += 1) {
    const marked = marks[index] ?? false
    if (marked !== currentMarked && current.length > 0) {
      parts.push({ text: current, marked: currentMarked })
      current = ''
    }
    currentMarked = marked
    current += text[index]
  }
  if (current.length > 0) parts.push({ text: current, marked: currentMarked })
  return parts
}

/** The UTF-16 length of the character that starts at `index`. */
function lengthAt(text: string, index: number): number {
  const code = text.codePointAt(index)
  return code !== undefined && code > 0xffff ? 2 : 1
}

// ─── Keys ────────────────────────────────────────────────────────────────

export type ListKey = 'ArrowDown' | 'ArrowUp' | 'Home' | 'End' | 'PageDown' | 'PageUp'

/** The row a key moves to from `index`, in a list of `count` rows with `page` rows to a page; no wrapping. */
export function moveIndex(index: number, count: number, key: ListKey, page: number): number {
  if (count === 0) return -1
  const from = Math.min(Math.max(index, 0), count - 1)
  const step = Math.max(1, page)
  switch (key) {
    case 'ArrowDown':
      return index < 0 ? 0 : Math.min(from + 1, count - 1)
    case 'ArrowUp':
      return Math.max(from - 1, 0)
    case 'Home':
      return 0
    case 'End':
      return count - 1
    case 'PageDown':
      return Math.min(from + step, count - 1)
    case 'PageUp':
      return Math.max(from - step, 0)
  }
}

/** The state of the search box when a key is pressed in it. */
export interface CaretState {
  readonly value: string
  readonly selectionStart: number | null
  readonly selectionEnd: number | null
}

/**
 * Whether a key pressed in the search box moves the list rather than the text (recorded): ↑ ↓
 * PageUp PageDown and Enter always do; ← and → only when the caret has nowhere to go that way (the box empty, or
 * the caret at that end with nothing selected); Home and End only while the box is empty, since in a box with text
 * they are the text's own keys.
 */
export function keyMovesList(key: string, caret: CaretState): boolean {
  if (key === 'ArrowDown' || key === 'ArrowUp' || key === 'PageDown' || key === 'PageUp' || key === 'Enter') return true
  const empty = caret.value.length === 0
  if (key === 'Home' || key === 'End') return empty
  const collapsed = caret.selectionStart === caret.selectionEnd
  if (key === 'ArrowLeft') return empty || (collapsed && caret.selectionStart === 0)
  if (key === 'ArrowRight') return empty || (collapsed && caret.selectionEnd === caret.value.length)
  return false
}
