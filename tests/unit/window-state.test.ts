import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Rectangle } from 'electron'
import type { WindowBounds } from '@shared/config'
import {
  WINDOW_BOUNDS_SAVE_DELAY_MS,
  attachWindowBoundsTracker,
  resolveWindowPlacement,
  usableSavedBounds,
  type TrackedWindow,
  type WindowPlacementInput
} from '../../src/main/window-state'

/**
 * where the main window opens, and how its place is saved. Off is main.dart's
 * maximize at launch; on reopens a place that is still on a display, and a parked end-to-end
 * window stays parked whatever is saved.
 */

const PRIMARY: Rectangle = { x: 0, y: 0, width: 1920, height: 1040 }
const SECOND: Rectangle = { x: 1920, y: 0, width: 2560, height: 1400 }

function input(overrides: Partial<WindowPlacementInput> = {}): WindowPlacementInput {
  return {
    restore: true,
    saved: null,
    workAreas: [PRIMARY, SECOND],
    parked: false,
    primaryWorkArea: PRIMARY,
    ...overrides
  }
}

const onPrimary: WindowBounds = { x: 100, y: 80, width: 1200, height: 800, maximized: false }
const onSecond: WindowBounds = { x: 2100, y: 200, width: 1400, height: 900, maximized: false }

describe('resolveWindowPlacement', () => {
  it('maximizes at launch while the setting is off, whatever is saved', () => {
    expect(resolveWindowPlacement(input({ restore: false }))).toEqual({ kind: 'default', maximize: true })
    expect(resolveWindowPlacement(input({ restore: false, saved: onPrimary }))).toEqual({
      kind: 'default',
      maximize: true
    })
  })

  it('keeps on-screen bounds', () => {
    expect(resolveWindowPlacement(input({ saved: onPrimary }))).toEqual({
      kind: 'restore',
      bounds: { x: 100, y: 80, width: 1200, height: 800 },
      maximize: false
    })
    expect(resolveWindowPlacement(input({ saved: onSecond }))).toEqual({
      kind: 'restore',
      bounds: { x: 2100, y: 200, width: 1400, height: 900 },
      maximize: false
    })
  })

  it('falls back to the centred default when the display the window was on is gone', () => {
    expect(resolveWindowPlacement(input({ saved: onSecond, workAreas: [PRIMARY] }))).toEqual({
      kind: 'default',
      maximize: false
    })
  })

  it('falls back when only a sliver of the window is still on a display', () => {
    const sliver: WindowBounds = { x: 1800, y: 100, width: 1200, height: 800, maximized: false }
    expect(resolveWindowPlacement(input({ saved: sliver, workAreas: [PRIMARY] }))).toEqual({
      kind: 'default',
      maximize: false
    })
  })

  it('falls back for tiny or zero bounds', () => {
    for (const saved of [
      { x: 100, y: 100, width: 0, height: 0, maximized: false },
      { x: 100, y: 100, width: 300, height: 200, maximized: false },
      { x: 100, y: 100, width: 1200, height: 10, maximized: false }
    ]) {
      expect(resolveWindowPlacement(input({ saved }))).toEqual({ kind: 'default', maximize: false })
    }
  })

  it('falls back to the default with nothing saved', () => {
    expect(resolveWindowPlacement(input())).toEqual({ kind: 'default', maximize: false })
  })

  it('honours maximized', () => {
    expect(resolveWindowPlacement(input({ saved: { ...onPrimary, maximized: true } }))).toEqual({
      kind: 'restore',
      bounds: { x: 100, y: 80, width: 1200, height: 800 },
      maximize: true
    })
    // Maximized on a display that is gone: maximized on the one that is left.
    expect(
      resolveWindowPlacement(input({ saved: { ...onSecond, maximized: true }, workAreas: [PRIMARY] }))
    ).toEqual({ kind: 'default', maximize: true })
  })

  it('shrinks a window larger than its display into it', () => {
    const big: WindowBounds = { x: -50, y: -20, width: 2400, height: 1300, maximized: false }
    expect(usableSavedBounds(big, [PRIMARY])).toEqual({ x: 0, y: 0, width: 1920, height: 1040 })
  })

  it('always parks a parked window, at the size it would otherwise have', () => {
    expect(resolveWindowPlacement(input({ parked: true, restore: false, saved: onPrimary }))).toEqual({
      kind: 'parked',
      size: { width: PRIMARY.width, height: PRIMARY.height }
    })
    expect(resolveWindowPlacement(input({ parked: true, saved: onSecond }))).toEqual({
      kind: 'parked',
      size: { width: 1400, height: 900 }
    })
    expect(resolveWindowPlacement(input({ parked: true, saved: { ...onPrimary, maximized: true } }))).toEqual({
      kind: 'parked',
      size: { width: PRIMARY.width, height: PRIMARY.height }
    })
    expect(resolveWindowPlacement(input({ parked: true, saved: onSecond, workAreas: [PRIMARY] }))).toEqual({
      kind: 'parked',
      size: { width: PRIMARY.width, height: PRIMARY.height }
    })
  })
})

/** A stand-in for the few `BrowserWindow` members the tracker uses. */
class FakeWindow {
  normal: Rectangle = { x: 10, y: 20, width: 1000, height: 700 }
  maximized = false
  minimized = false
  fullScreen = false
  destroyed = false
  private readonly listeners = new Map<string, (() => void)[]>()

  getNormalBounds(): Rectangle {
    return this.normal
  }
  isMaximized(): boolean {
    return this.maximized
  }
  isMinimized(): boolean {
    return this.minimized
  }
  isFullScreen(): boolean {
    return this.fullScreen
  }
  isDestroyed(): boolean {
    return this.destroyed
  }
  on(event: string, listener: () => void): this {
    this.listeners.set(event, [...(this.listeners.get(event) ?? []), listener])
    return this
  }
  emit(event: string): void {
    for (const listener of this.listeners.get(event) ?? []) listener()
  }
}

function track(window: FakeWindow, enabled: () => boolean): WindowBounds[] {
  const saved: WindowBounds[] = []
  attachWindowBoundsTracker(window as unknown as TrackedWindow, { enabled, save: (b) => saved.push(b) })
  return saved
}

describe('attachWindowBoundsTracker', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('saves once, after the moves and resizes stop', () => {
    const window = new FakeWindow()
    const saved = track(window, () => true)
    window.emit('move')
    window.emit('resize')
    window.normal = { x: 30, y: 40, width: 1100, height: 750 }
    window.emit('move')
    expect(saved).toEqual([])
    vi.advanceTimersByTime(WINDOW_BOUNDS_SAVE_DELAY_MS)
    expect(saved).toEqual([{ x: 30, y: 40, width: 1100, height: 750, maximized: false }])
  })

  it('saves the normal bounds and the flag while maximized', () => {
    const window = new FakeWindow()
    const saved = track(window, () => true)
    window.maximized = true
    window.emit('maximize')
    vi.advanceTimersByTime(WINDOW_BOUNDS_SAVE_DELAY_MS)
    expect(saved).toEqual([{ x: 10, y: 20, width: 1000, height: 700, maximized: true }])
  })

  it('saves at once on close', () => {
    const window = new FakeWindow()
    const saved = track(window, () => true)
    window.emit('move')
    window.emit('close')
    expect(saved).toHaveLength(1)
    vi.advanceTimersByTime(WINDOW_BOUNDS_SAVE_DELAY_MS * 2)
    expect(saved).toHaveLength(1)
  })

  it('keeps a resize followed by a minimize within the delay, and saves it even if closed while minimized', () => {
    const window = new FakeWindow()
    const saved = track(window, () => true)
    window.normal = { x: 50, y: 60, width: 1200, height: 800 }
    window.emit('resize')
    window.minimized = true
    window.emit('move')
    vi.advanceTimersByTime(WINDOW_BOUNDS_SAVE_DELAY_MS)
    window.emit('close')
    expect(saved).toContainEqual({ x: 50, y: 60, width: 1200, height: 800, maximized: false })
  })

  it('saves nothing while the setting is off, or while minimized or full screen', () => {
    let enabled = false
    const window = new FakeWindow()
    const saved = track(window, () => enabled)
    window.emit('move')
    window.emit('close')
    vi.advanceTimersByTime(WINDOW_BOUNDS_SAVE_DELAY_MS)
    expect(saved).toEqual([])

    enabled = true
    window.minimized = true
    window.emit('close')
    window.minimized = false
    window.fullScreen = true
    window.emit('resize')
    vi.advanceTimersByTime(WINDOW_BOUNDS_SAVE_DELAY_MS)
    expect(saved).toEqual([])
  })
})
