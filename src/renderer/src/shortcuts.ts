import { AppTabs, TAB_SHORTCUT_COUNT } from '@shared/app-tabs'

/**
 * Kept pure and separate from the
 * component tree for the same reason the original is: the shell dispatches these
 * from a global key handler, not from focus-based dispatch.
 */

export type AppShortcut =
  /** Ctrl+K — open the command palette. */
  | 'commandPalette'
  /** Ctrl+H — show/hide the history panel. */
  | 'toggleHistory'
  /** Ctrl+B — collapse/expand the settings sidebar. */
  | 'toggleSettings'
  /** Ctrl+N — new chat or session for the active tab. */
  | 'newSession'
  /** Ctrl+/ (or F1) — show the keyboard shortcut cheatsheet. */
  | 'showShortcuts'
  /** Ctrl+, — open the Settings page. */
  | 'openSettings'
  /**
   * Esc — stop whatever the active tab is generating. Unlike the others this one
   * is conditional: the shell must leave the event unclaimed when nothing is
   * running, or Esc stops dismissing overlays and stops working inside text
   * fields.
   */
  | 'cancelGeneration'

/** Maps a raw key event to an `AppShortcut`, or null if it is not one. */
export function matchAppShortcut(event: KeyboardEvent): AppShortcut | null {
  if (event.type !== 'keydown') return null

  // Bare keys, checked before the Ctrl guard below. Both must be unmodified:
  // Shift+Esc and Ctrl+F1 belong to whatever else wants them.
  if (!event.ctrlKey && !event.altKey && !event.metaKey && !event.shiftKey) {
    if (event.key === 'Escape') return 'cancelGeneration'
    if (event.key === 'F1') return 'showShortcuts'
    return null
  }

  // Require a bare Ctrl chord. Alt+Ctrl is AltGr on many layouts and produces
  // real characters, so those must fall through to the focused field.
  if (!event.ctrlKey) return null
  if (event.altKey || event.metaKey) return null

  // Ctrl+/ is the one exception to the no-Shift rule: on layouts where '/' sits
  // behind Shift, Ctrl+? is the same physical chord.
  if (event.code === 'Slash' || event.code === 'NumpadDivide') return 'showShortcuts'

  if (event.shiftKey) return null

  switch (event.code) {
    case 'KeyK':
      return 'commandPalette'
    case 'KeyH':
      return 'toggleHistory'
    case 'KeyB':
      return 'toggleSettings'
    case 'KeyN':
      return 'newSession'
    // By physical key, like the others: the comma's own key on every layout.
    case 'Comma':
      return 'openSettings'
    default:
      return null
  }
}

/**
 * Row-digit keys in tab order, plus the numpad equivalents. Nine of each,
 * because no tab has Ctrl+0 (MAIN takes it to reset the interface size) and
 * there is no Ctrl+10 — `TAB_SHORTCUT_COUNT` is the same
 * number and is what the cheatsheet reads.
 */
const DIGIT_CODES: readonly string[] = [
  'Digit1',
  'Digit2',
  'Digit3',
  'Digit4',
  'Digit5',
  'Digit6',
  'Digit7',
  'Digit8',
  'Digit9'
]

const NUMPAD_CODES: readonly string[] = [
  'Numpad1',
  'Numpad2',
  'Numpad3',
  'Numpad4',
  'Numpad5',
  'Numpad6',
  'Numpad7',
  'Numpad8',
  'Numpad9'
]

/** Ctrl+1..9 → a tab index, or null when the event is not one. */
export function matchTabShortcut(event: KeyboardEvent): number | null {
  if (event.type !== 'keydown') return null
  if (!event.ctrlKey) return null
  if (event.altKey || event.metaKey) return null
  if (event.shiftKey) return null

  let index = DIGIT_CODES.indexOf(event.code)
  if (index < 0) index = NUMPAD_CODES.indexOf(event.code)
  if (index < 0) return null

  // Stays honest in both directions: Ctrl+9 against eight tabs is not a
  // shortcut, and the tenth tab has no digit to be reached by, so the key falls
  // through to whatever has focus.
  if (index >= AppTabs.count || index >= TAB_SHORTCUT_COUNT) return null
  return index
}

/** Human-readable accelerator, for tooltips and the cheatsheet's hint row. */
export function shortcutLabel(shortcut: AppShortcut): string {
  switch (shortcut) {
    case 'commandPalette':
      return 'Ctrl+K'
    case 'toggleHistory':
      return 'Ctrl+H'
    case 'toggleSettings':
      return 'Ctrl+B'
    case 'newSession':
      return 'Ctrl+N'
    case 'showShortcuts':
      return 'Ctrl+/'
    case 'openSettings':
      return 'Ctrl+,'
    case 'cancelGeneration':
      return 'Esc'
  }
}

/** What an Enter-family press in a message composer should do. */
export type ComposerKeyAction = 'send' | 'newline'

/**
 * Resolves Enter presses in a message composer.
 *
 * Ctrl+Enter always sends and Shift+Enter always inserts a newline, whatever
 * `sendWithEnter` says: those two are muscle memory from every other chat
 * client, and a preference that silently redefined them would be worse than no
 * preference at all.
 */
export function matchComposerKey(
  event: KeyboardEvent | React.KeyboardEvent,
  options: { sendWithEnter: boolean }
): ComposerKeyAction | null {
  if (event.key !== 'Enter') return null

  // Alt+Enter is a window-manager chord on several platforms; never claim it.
  if (event.altKey) return null

  // Cmd+Enter on macOS is the same gesture as Ctrl+Enter elsewhere.
  if (event.ctrlKey || event.metaKey) return 'send'
  if (event.shiftKey) return 'newline'

  return options.sendWithEnter ? 'send' : 'newline'
}
