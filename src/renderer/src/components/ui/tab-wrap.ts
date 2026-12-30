import type { KeyboardEvent } from 'react'

/**
 * Tab and Shift+Tab at the edges of a modal popup.
 *
 * Base UI traps the focus of a modal dialog with two focus guards: hidden spans just before and
 * just after the popup, outside it. Tab from the popup's last control lands on the guard after
 * it, which sends the focus to the first control on the next animation frame (Shift+Tab, the
 * guard before it, to the last). For that frame the focus is outside the dialog: its
 * `:focus-within` drops, an `aria-hidden` element holds the focus, and a second Tab that arrives
 * first (keys queued behind a long task) goes on into the page behind. The design audit's walk
 * met the guard there and took it for focus leaving the dialog.
 *
 * `wrapTabAtEdges`, the popup's own key handler, wraps on the key press instead, so the focus
 * goes from the last control straight to the first and never leaves the popup. It acts only
 * where the browser would have left the popup, and wraps to the controls Base UI's guards would
 * have chosen, so every Tab stop and the order of them stay what they were.
 */

/** What can take the focus by Tab, before the checks of `isTabStop`. */
const FOCUSABLE = [
  'a[href]',
  'area[href]',
  'button',
  'input:not([type="hidden"])',
  'select',
  'textarea',
  'iframe',
  'summary',
  'audio[controls]',
  'video[controls]',
  '[contenteditable]:not([contenteditable="false"])',
  '[tabindex]'
].join(',')

/** Whether `el` is drawn. jsdom has no layout and no `checkVisibility`: there everything is. */
function isShown(el: HTMLElement): boolean {
  return typeof el.checkVisibility !== 'function' || el.checkVisibility({ visibilityProperty: true })
}

function isTabStop(el: HTMLElement): boolean {
  return el.tabIndex >= 0 && !el.matches(':disabled') && el.closest('[inert]') === null && isShown(el)
}

/** The group a native radio belongs to; the browser gives a named group one stop. */
function radioGroup(el: Element): string | null {
  return el instanceof HTMLInputElement && el.type === 'radio' && el.name !== '' ? el.name : null
}

/**
 * The popup's Tab stops in document order. A radio group with a chosen radio is that radio
 * alone; one with none chosen is entered at either end, so all of its radios stay.
 */
function tabStops(popup: HTMLElement): HTMLElement[] {
  const candidates = Array.from(popup.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(isTabStop)
  const chosen = new Set<string>()
  for (const el of candidates) {
    const group = radioGroup(el)
    if (group !== null && (el as HTMLInputElement).checked) chosen.add(group)
  }
  return candidates.filter((el) => {
    const group = radioGroup(el)
    return group === null || !chosen.has(group) || (el as HTMLInputElement).checked
  })
}

/**
 * Whether Chromium tabs to `el` as a scroll container: one whose content overflows, with nothing
 * focusable inside it to scroll it by.
 */
function isScrollStop(el: HTMLElement): boolean {
  if (el.hasAttribute('tabindex') || !isShown(el)) return false
  const style = getComputedStyle(el)
  const scrolls = (overflow: string, content: number, box: number): boolean =>
    (overflow === 'auto' || overflow === 'scroll') && content > box
  if (!scrolls(style.overflowY, el.scrollHeight, el.clientHeight) && !scrolls(style.overflowX, el.scrollWidth, el.clientWidth)) {
    return false
  }
  return !Array.from(el.querySelectorAll<HTMLElement>(FOCUSABLE)).some(isTabStop)
}

/** The popup's key handler: wraps Tab and Shift+Tab inside it where the browser would leave it. */
export function wrapTabAtEdges(event: KeyboardEvent<HTMLElement>): void {
  if (event.key !== 'Tab' || event.altKey || event.ctrlKey || event.metaKey) return
  if (event.isDefaultPrevented() || event.nativeEvent.defaultPrevented) return
  const popup = event.currentTarget
  const from = event.target
  // A popup portalled out of this one (a menu, a picker, a dialog over it) keeps its own keys.
  if (!(from instanceof HTMLElement) || !popup.contains(from)) return

  const back = event.shiftKey
  const toward = back ? Node.DOCUMENT_POSITION_PRECEDING : Node.DOCUMENT_POSITION_FOLLOWING
  const beyond = (el: Element): boolean => el !== from && (from.compareDocumentPosition(el) & toward) !== 0
  const stops = tabStops(popup)
  // Tab leaves a radio group, so the other radios of the one it is in are not ahead of it.
  const group = radioGroup(from)
  if (stops.some((el) => (group === null || radioGroup(el) !== group) && beyond(el))) return
  if (Array.from(popup.querySelectorAll<HTMLElement>('*')).some((el) => beyond(el) && isScrollStop(el))) return

  event.preventDefault()
  // Never onto a focus guard of a popover whose button is in the popup: focusing one closes that
  // popover and sends the focus on from its button, which may be out of the popup.
  const ends = stops.filter((el) => !el.hasAttribute('data-base-ui-focus-guard'))
  const target = back ? ends[ends.length - 1] : ends[0]
  ;(target ?? popup).focus()
}
