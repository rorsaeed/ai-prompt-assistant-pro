import type { BrowserWindow, Input, Screen } from 'electron'
import {
  UI_ZOOM_DEFAULT,
  clampUiZoom,
  stepUiZoom,
  type UiZoomDirection
} from '@shared/ui-zoom'

/**
 * The interface size, applied where the window lives.
 *
 * `ui_zoom` in `config.json` is the one source of truth. MAIN turns it into the
 * window's zoom factor, and MAIN hears the two gestures that change it without a
 * control: Ctrl + wheel (`zoom-changed`, which Chromium raises only for a wheel the
 * page did not claim, so the Storyboard timeline keeps its own Ctrl + wheel) and
 * Ctrl + plus / minus / zero (`before-input-event`, which also covers a dialog and the
 * SVG preview's frame, and stops the default menu's unsaved zoom from running too).
 * Nothing here needs a channel: a control in the renderer writes `ui_zoom` through the
 * ordinary config patch, and every change comes back on `config:changed`.
 */

/** The window's minimum size at 100%. */
export const BASE_MIN_WIDTH = 800
export const BASE_MIN_HEIGHT = 600

export type UiZoomCommand = UiZoomDirection | 'reset'

type KeyInput = Pick<Input, 'type' | 'control' | 'alt' | 'meta' | 'key' | 'code'>

/**
 * Ctrl with plus or equals (in), minus (out) or zero (reset), on the main block or the
 * number pad. Alt and Meta rule a chord out, so AltGr, which Windows reports as
 * Ctrl + Alt, still types its character.
 */
export function matchUiZoomKey(input: KeyInput): UiZoomCommand | null {
  if (input.type !== 'keyDown') return null
  if (!input.control || input.alt || input.meta) return null
  if (input.key === '+' || input.key === '=' || input.code === 'NumpadAdd') return 'in'
  if (input.key === '-' || input.code === 'NumpadSubtract') return 'out'
  if (input.key === '0' || input.code === 'Digit0' || input.code === 'Numpad0') return 'reset'
  return null
}

/** The size a command leads to from `current`. */
export function uiZoomAfter(current: number, command: UiZoomCommand): number {
  return command === 'reset' ? UI_ZOOM_DEFAULT : stepUiZoom(current, command)
}

/**
 * The minimum window size at a zoom: what keeps 800 x 600 CSS pixels of room, capped at
 * the display's work area so a small screen can still hold the window.
 */
export function minimumSizeAt(
  percent: number,
  workArea: { width: number; height: number }
): { width: number; height: number } {
  const factor = clampUiZoom(percent) / 100
  return {
    width: Math.min(Math.round(BASE_MIN_WIDTH * factor), workArea.width),
    height: Math.min(Math.round(BASE_MIN_HEIGHT * factor), workArea.height)
  }
}

type ZoomScreen = Pick<Screen, 'getDisplayMatching'>

/** Windows that follow `ui_zoom`. The data-folder import's progress panel does not. */
const zoomedWindows = new WeakSet<BrowserWindow>()

function applyUiZoom(window: BrowserWindow, percent: number, screen: ZoomScreen): void {
  if (window.isDestroyed()) return
  window.webContents.setZoomFactor(clampUiZoom(percent) / 100)

  const minimum = minimumSizeAt(percent, screen.getDisplayMatching(window.getBounds()).workAreaSize)
  window.setMinimumSize(minimum.width, minimum.height)
  if (window.isMaximized() || window.isFullScreen()) return
  const [width = 0, height = 0] = window.getSize()
  if (width < minimum.width || height < minimum.height) {
    window.setSize(Math.max(width, minimum.width), Math.max(height, minimum.height))
  }
}

/** Re-applies the stored size to a window that follows it; any other window is left alone. */
export function syncUiZoom(window: BrowserWindow, percent: number, screen: ZoomScreen): void {
  if (zoomedWindows.has(window)) applyUiZoom(window, percent, screen)
}

export interface UiZoomBinding {
  /** The stored `ui_zoom`. */
  read: () => number
  /** Stores a new `ui_zoom` and tells every window. Called only when the value changes. */
  write: (percent: number) => void
  screen: ZoomScreen
}

/**
 * Makes `window` follow `ui_zoom`, and turns Ctrl + wheel and the three chords into a new
 * stored value.
 *
 * The size is applied now, after every load, and after every in-page navigation. That last
 * one is not a formality: Chromium remembers zoom per host, a `file:` page has no host, so
 * the key is the whole URL, hash included, and each tab is its own hash route. Without it
 * the first tab switch leaves the window on a URL with no zoom of its own, which reads as
 * 100% and is drawn at 100% as soon as the page is next laid out. Applied on the
 * navigation itself, no frame is drawn at the wrong size.
 */
export function attachUiZoom(window: BrowserWindow, binding: UiZoomBinding): void {
  zoomedWindows.add(window)
  const apply = (): void => applyUiZoom(window, binding.read(), binding.screen)
  const run = (command: UiZoomCommand): void => {
    const current = clampUiZoom(binding.read())
    const next = uiZoomAfter(current, command)
    if (next !== current) binding.write(next)
  }

  apply()
  window.webContents.on('did-finish-load', apply)
  window.webContents.on('did-navigate-in-page', apply)
  window.webContents.on('zoom-changed', (_event, direction) => run(direction))
  window.webContents.on('before-input-event', (event, input) => {
    const command = matchUiZoomKey(input)
    if (command === null) return
    event.preventDefault()
    run(command)
  })
}
