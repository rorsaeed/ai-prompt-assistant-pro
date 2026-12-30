import type { BrowserWindow, Rectangle, Screen } from 'electron'

/**
 * `APA_BACKGROUND_WINDOW=1` — a test hook. `playwright.config.ts` sets it for every
 * end-to-end run, because a suite launches the app dozens of times and each real
 * launch maximizes a window over whatever the developer is doing and takes the
 * keyboard. No real launch sets it.
 *
 * In that mode every window the app opens is *parked*: it keeps the size it would
 * otherwise have, sits beyond the left edge of every display, is shown without
 * being activated and can never take focus. Chromium keeps painting a parked
 * window — animation frames run, `capturePage` and Playwright's screenshots work —
 * and Playwright emulates page focus itself, so the suites drive the same app.
 *
 * The parked main window has no resize border (`thickFrame: false`): on Electron 45 a
 * frameless window off every display that keeps one is resized 16 x 8 px larger than asked, so a
 * suite's `setSize` / `setContentSize` would never give the page the size it measures at.
 */
export function backgroundWindowRequested(env: NodeJS.ProcessEnv = process.env): boolean {
  return env['APA_BACKGROUND_WINDOW'] === '1'
}

/** Clear of every display by a wide margin, shadow and resize border included. */
const PARK_GAP = 4000

type DisplaySource = Pick<Screen, 'getAllDisplays' | 'getPrimaryDisplay'>

/** The left edge at which a window `width` wide overlaps no display at all. */
export function parkedX(displays: readonly Rectangle[], width: number): number {
  const leftmost = displays.reduce((min, display) => Math.min(min, display.x), 0)
  return leftmost - width - PARK_GAP
}

function displayBounds(screen: DisplaySource): Rectangle[] {
  return screen.getAllDisplays().map((display) => display.bounds)
}

/** Where a parked window `width` wide goes. */
export function parkedPosition(screen: DisplaySource, width: number): { x: number; y: number } {
  return { x: parkedX(displayBounds(screen), width), y: 0 }
}

/**
 * Maximizing a parked window brings it onto a display, and Windows restores it
 * there rather than to where it was. Re-park it whenever it leaves the maximized
 * state, so the test of the maximize button does not leave a window on the
 * developer's screen for the rest of the run.
 */
export function keepParked(window: BrowserWindow, screen: DisplaySource): void {
  window.on('unmaximize', () => {
    if (window.isDestroyed()) return
    const [width = 0] = window.getSize()
    const { x, y } = parkedPosition(screen, width)
    window.setPosition(x, y)
  })
}
