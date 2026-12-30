import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { BACKGROUND_TUNING, DashboardBackground } from '@/components/home/DashboardBackground'
import { setAlpha } from '@/theme/srgb'

/**
 * The Home background is an endless `requestAnimationFrame` loop on a canvas,
 * which neither CSS nor `document.getAnimations()` can see. These tests drive
 * its frames by hand, with a fake 2D context, to prove it honours a request
 * for less motion (motion.md §4.6): one still frame, and no loop — and that it is the
 * original painter, coloured by the theme rather than a fixed navy.
 */

type FrameCallback = (now: number) => void

let pending: Map<number, FrameCallback>
let nextHandle: number
let fills: number
/** Every gradient stop painted, in order, as `[offset, colour]`. */
let stops: Array<[number, string]>
let reduced: boolean
let mediaListeners: Set<(event: MediaQueryListEvent) => void>

/** Runs the callbacks queued for one frame, as the browser would. */
function flushFrame(): void {
  const callbacks = [...pending.values()]
  pending.clear()
  act(() => {
    for (const callback of callbacks) callback(performance.now())
  })
}

function fakeContext(): CanvasRenderingContext2D {
  const gradient = {
    addColorStop: (offset: number, colour: string): void => {
      stops.push([offset, colour])
    }
  }
  return {
    setTransform: (): void => {},
    clearRect: (): void => {},
    createLinearGradient: () => gradient,
    createRadialGradient: () => gradient,
    fillRect: (): void => {
      fills++
    },
    beginPath: (): void => {},
    moveTo: (): void => {},
    bezierCurveTo: (): void => {},
    stroke: (): void => {},
    arc: (): void => {},
    fill: (): void => {},
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1
  } as unknown as CanvasRenderingContext2D
}

function setReduced(value: boolean): void {
  reduced = value
  const event = { matches: value, media: '(prefers-reduced-motion: reduce)' } as MediaQueryListEvent
  act(() => {
    for (const listener of mediaListeners) listener(event)
  })
}

beforeEach(() => {
  pending = new Map()
  nextHandle = 1
  fills = 0
  stops = []
  reduced = false
  mediaListeners = new Set()
  vi.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
    const handle = nextHandle++
    pending.set(handle, callback)
    return handle
  })
  vi.spyOn(window, 'cancelAnimationFrame').mockImplementation((handle) => {
    pending.delete(handle)
  })
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(
    (() => fakeContext()) as unknown as HTMLCanvasElement['getContext']
  )
  Object.defineProperty(window, 'matchMedia', {
    configurable: true,
    writable: true,
    value: (query: string): MediaQueryList =>
      ({
        media: query,
        get matches() {
          return query === '(prefers-reduced-motion: reduce)' && reduced
        },
        addEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => {
          mediaListeners.add(listener)
        },
        removeEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => {
          mediaListeners.delete(listener)
        }
      }) as unknown as MediaQueryList
  })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  Reflect.deleteProperty(window, 'matchMedia')
})

/** The original painter has no glow, so a frame is exactly one fill of the wash. */
function renderBackground(): void {
  const host = document.createElement('div')
  Object.defineProperty(host, 'clientWidth', { configurable: true, value: 800 })
  Object.defineProperty(host, 'clientHeight', { configurable: true, value: 600 })
  document.body.appendChild(host)
  render(
    <DashboardBackground
      primary="#0a141e"
      secondary="#28323c"
      surface="#fafafa"
      washMid="#f0f0f0"
      washEnd="#e6e6e6"
    />,
    { container: host }
  )
}

describe('DashboardBackground', () => {
  it('keeps repainting every frame when motion is allowed', () => {
    renderBackground()
    flushFrame()
    flushFrame()
    flushFrame()
    expect(fills).toBe(3)
    expect(pending.size).toBe(1)
  })

  it('paints one still frame and schedules no further frames under reduced motion', () => {
    reduced = true
    renderBackground()
    flushFrame()
    expect(fills).toBe(1)
    expect(pending.size).toBe(0)
  })

  it('repaints its still frame once when the colours change under reduced motion', () => {
    reduced = true
    const { rerender } = render(
      <DashboardBackground
        primary="#0a141e"
        secondary="#28323c"
        surface="#fafafa"
        washMid="#f0f0f0"
        washEnd="#e6e6e6"
      />
    )
    const canvas = document.querySelector('canvas') as HTMLCanvasElement
    const host = canvas.parentElement as HTMLElement
    Object.defineProperty(host, 'clientWidth', { configurable: true, value: 800 })
    Object.defineProperty(host, 'clientHeight', { configurable: true, value: 600 })
    flushFrame()
    expect(fills).toBe(1)

    rerender(
      <DashboardBackground
        primary="#c8141e"
        secondary="#28323c"
        surface="#fafafa"
        washMid="#f0f0f0"
        washEnd="#e6e6e6"
      />
    )
    flushFrame()
    expect(fills).toBe(2)
    expect(pending.size).toBe(0)
  })

  it('stops looping when reduced motion is turned on, and resumes when it is turned off', () => {
    renderBackground()
    flushFrame()
    expect(pending.size).toBe(1)

    setReduced(true)
    flushFrame()
    const stillFills = fills
    expect(pending.size).toBe(0)

    setReduced(false)
    flushFrame()
    flushFrame()
    expect(fills).toBeGreaterThan(stillFills)
    expect(pending.size).toBe(1)
  })

  it('leaves no frame and no media listener behind on unmount', () => {
    renderBackground()
    flushFrame()
    cleanup()
    expect(pending.size).toBe(0)
    expect(mediaListeners.size).toBe(0)
  })
})

describe('the original painter', () => {
  it('paints one wash a frame, with no glow, in every design', () => {
    renderBackground()
    flushFrame()
    expect(fills).toBe(1)
  })

  it("draws the wash from the theme's surfaces at the original strengths, not a fixed navy", () => {
    renderBackground()
    flushFrame()
    const [page, middle, end] = BACKGROUND_TUNING.wash
    // The first gradient is the wash: page, app surface, inset surface (main: 0.2 / 0.62 / 0.48).
    expect(stops.slice(0, 3)).toEqual([
      [0, setAlpha('#fafafa', page)],
      [0.5, setAlpha('#f0f0f0', middle)],
      [1, setAlpha('#e6e6e6', end)]
    ])
    expect(BACKGROUND_TUNING.wash).toEqual([0.2, 0.62, 0.48])
    // The strokes are the accent and the accent as text.
    expect(stops[4]).toEqual([1 / 3, setAlpha('#0a141e', BACKGROUND_TUNING.wave[0])])
    expect(stops[5]).toEqual([2 / 3, setAlpha('#28323c', BACKGROUND_TUNING.wave[1])])
    for (const [, colour] of stops) {
      expect(colour.toLowerCase()).not.toContain('1c1b2e')
      expect(colour.toLowerCase()).not.toContain('0f172a')
    }
  })

  it('keeps every layer faint enough to sit under text', () => {
    // The strokes and particles are the accent, which text is not designed against, so they
    // stay faint: main's own 0.2 / 0.12 strokes and 0.24 particles. The wash is the theme's own
    // surfaces, which text is designed against, so main's 0.62 cannot take text off its colours;
    // it stays translucent so the strokes and the page show through it.
    expect(Math.max(...BACKGROUND_TUNING.wave, BACKGROUND_TUNING.particles)).toBeLessThanOrEqual(0.25)
    expect(Math.max(...BACKGROUND_TUNING.wash)).toBeLessThanOrEqual(0.62)
  })

  it('repaints its still frame when the page is resized under reduced motion', () => {
    const observers: Array<() => void> = []
    const disconnect = vi.fn()
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(callback: () => void) {
          observers.push(callback)
        }
        observe(): void {}
        disconnect(): void {
          disconnect()
        }
      }
    )
    try {
      reduced = true
      renderBackground()
      flushFrame()
      expect(fills).toBe(1)
      act(() => {
        for (const callback of observers) callback()
      })
      flushFrame()
      expect(fills).toBe(2)
      expect(pending.size).toBe(0)
      cleanup()
      expect(disconnect).toHaveBeenCalled()
    } finally {
      vi.unstubAllGlobals()
    }
  })
})
