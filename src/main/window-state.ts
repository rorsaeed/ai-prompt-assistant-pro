import type { BrowserWindow, Rectangle } from 'electron'
import type { WindowBounds } from '@shared/config'

/**
 * The main window's size and place across launches.
 *
 * With `window_restore_bounds` off — the default — the window opens centred at 1400×900 and is
 * maximized once it is ready and:109-116 did. With it on, MAIN saves
 * the window's normal bounds and its maximized state as the user moves, resizes and closes it,
 * and the next launch reopens it there, if that place is still on a display.
 *
 * A parked end-to-end window (`APA_BACKGROUND_WINDOW`) stays parked whatever is saved: it only
 * takes the size it would otherwise have, as `background-window.ts` promises.
 */

/** The window's first size and its minimum. */
export const DEFAULT_WINDOW_SIZE = { width: 1400, height: 900 } as const
export const MIN_WINDOW_SIZE = { width: 800, height: 600 } as const

/**
 * How much of a saved window must still lie on one display's work area to be reopened there:
 * enough of its top to grab and move it. Less than this and the display it was on is gone,
 * moved or smaller, and the window opens centred instead.
 */
export const MIN_VISIBLE_SIZE = { width: 200, height: 120 } as const

/** How long MAIN waits after the last move or resize before it saves. */
export const WINDOW_BOUNDS_SAVE_DELAY_MS = 500

/**
 * How the window opens.
 * - `default` — centred 1400×900; `maximize` says whether `ready-to-show` maximizes it.
 * - `restore` — at `bounds`, maximized afterwards when it was maximized when saved.
 * - `parked` — off every display at `size`, shown without being activated, never maximized.
 */
export type WindowPlacement =
  | { readonly kind: 'default'; readonly maximize: boolean }
  | { readonly kind: 'restore'; readonly bounds: Rectangle; readonly maximize: boolean }
  | { readonly kind: 'parked'; readonly size: { readonly width: number; readonly height: number } }

export interface WindowPlacementInput {
  readonly restore: boolean
  readonly saved: WindowBounds | null
  /** Every display's work area. */
  readonly workAreas: readonly Rectangle[]
  /** True for an end-to-end window (`backgroundWindowRequested`). */
  readonly parked: boolean
  /** The primary display's work area: a parked window's size when nothing else gives one. */
  readonly primaryWorkArea: Rectangle
}

function intersection(a: Rectangle, b: Rectangle): { width: number; height: number } {
  const width = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x)
  const height = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y)
  return { width: Math.max(0, width), height: Math.max(0, height) }
}

function usableSize(bounds: WindowBounds): boolean {
  const values = [bounds.x, bounds.y, bounds.width, bounds.height]
  if (!values.every((value) => Number.isFinite(value))) return false
  return bounds.width >= MIN_WINDOW_SIZE.width && bounds.height >= MIN_WINDOW_SIZE.height
}

/**
 * The saved bounds as they can be reopened: on the display they overlap most, shrunk to fit its
 * work area and moved inside it. `null` when they are too small or no display shows enough of
 * them.
 */
export function usableSavedBounds(saved: WindowBounds | null, workAreas: readonly Rectangle[]): Rectangle | null {
  if (saved === null || !usableSize(saved)) return null
  let best: { area: Rectangle; overlap: number } | null = null
  for (const area of workAreas) {
    const shared = intersection(saved, area)
    if (shared.width < MIN_VISIBLE_SIZE.width || shared.height < MIN_VISIBLE_SIZE.height) continue
    const overlap = shared.width * shared.height
    if (best === null || overlap > best.overlap) best = { area, overlap }
  }
  if (best === null) return null
  const { area } = best
  const width = Math.min(saved.width, area.width)
  const height = Math.min(saved.height, area.height)
  const x = Math.min(Math.max(saved.x, area.x), area.x + area.width - width)
  const y = Math.min(Math.max(saved.y, area.y), area.y + area.height - height)
  return { x, y, width, height }
}

/** The one decision of how the window opens. Pure; `createWindow` applies it. */
export function resolveWindowPlacement(input: WindowPlacementInput): WindowPlacement {
  const restored = input.restore ? usableSavedBounds(input.saved, input.workAreas) : null
  const maximizedWhenSaved = input.saved?.maximized === true
  if (input.parked) {
    // The size the window would otherwise have: the work area for a maximized window, as
    // `parkedMainWindowBounds` has always given it, or the restored size.
    if (restored !== null && !maximizedWhenSaved) {
      return { kind: 'parked', size: { width: restored.width, height: restored.height } }
    }
    return { kind: 'parked', size: { width: input.primaryWorkArea.width, height: input.primaryWorkArea.height } }
  }
  if (!input.restore) return { kind: 'default', maximize: true }
  if (restored === null) return { kind: 'default', maximize: maximizedWhenSaved }
  return { kind: 'restore', bounds: restored, maximize: maximizedWhenSaved }
}

/** What the tracker needs of the window: a `BrowserWindow` or a test's stand-in. */
export type TrackedWindow = Pick<
  BrowserWindow,
  'getNormalBounds' | 'isMaximized' | 'isMinimized' | 'isFullScreen' | 'isDestroyed' | 'on'
>

export interface WindowBoundsTrackerOptions {
  /** Read at every event, so turning the setting on or off takes effect at once. */
  readonly enabled: () => boolean
  readonly save: (bounds: WindowBounds) => void
  readonly delayMs?: number
}

/** The window's state as saved, or `null` while it is minimized or full screen. */
export function currentWindowBounds(window: TrackedWindow): WindowBounds | null {
  if (window.isDestroyed() || window.isMinimized() || window.isFullScreen()) return null
  const normal = window.getNormalBounds()
  return {
    x: Math.round(normal.x),
    y: Math.round(normal.y),
    width: Math.round(normal.width),
    height: Math.round(normal.height),
    maximized: window.isMaximized()
  }
}

/**
 * Saves the window's bounds on move, resize and maximize changes (debounced) and at once on
 * close, while `enabled` says so. Never attached to a parked window: its place is off screen.
 */
export function attachWindowBoundsTracker(window: TrackedWindow, options: WindowBoundsTrackerOptions): () => void {
  const delay = options.delayMs ?? WINDOW_BOUNDS_SAVE_DELAY_MS
  let timer: ReturnType<typeof setTimeout> | null = null
  // The last readable bounds, taken when the event arrived: a minimize or full screen that
  // follows within the delay must not drop the move or resize before it.
  let pending: WindowBounds | null = null
  const saveNow = (): void => {
    if (!options.enabled()) return
    const bounds = currentWindowBounds(window) ?? pending
    pending = null
    if (bounds !== null) options.save(bounds)
  }
  const cancel = (): void => {
    if (timer !== null) clearTimeout(timer)
    timer = null
  }
  const schedule = (): void => {
    if (!options.enabled()) return
    pending = currentWindowBounds(window) ?? pending
    cancel()
    timer = setTimeout(() => {
      timer = null
      saveNow()
    }, delay)
  }
  window.on('move', schedule)
  window.on('resize', schedule)
  window.on('maximize', schedule)
  window.on('unmaximize', schedule)
  window.on('close', () => {
    cancel()
    saveNow()
  })
  window.on('closed', cancel)
  return cancel
}
