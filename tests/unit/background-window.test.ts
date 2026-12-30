import { EventEmitter } from 'node:events'
import type { BrowserWindow, Display, Rectangle } from 'electron'
import { describe, expect, it } from 'vitest'
import {
  backgroundWindowRequested,
  keepParked,
  parkedPosition,
  parkedX
} from '../../src/main/background-window'

/**
 * `APA_BACKGROUND_WINDOW` keeps the end-to-end suites' windows off the developer's
 * displays. The arithmetic has to clear every display wherever it sits — a
 * secondary monitor to the left of the primary is the common case it must survive.
 */

function display(bounds: Rectangle, workArea: Rectangle = bounds): Display {
  return { bounds, workArea } as Display
}

const PRIMARY = display(
  { x: 0, y: 0, width: 2560, height: 1440 },
  { x: 0, y: 0, width: 2560, height: 1392 }
)
const LEFT = display({ x: -1920, y: 225, width: 1920, height: 1080 })

function screenOf(primary: Display, ...others: Display[]): {
  getPrimaryDisplay: () => Display
  getAllDisplays: () => Display[]
} {
  return { getPrimaryDisplay: () => primary, getAllDisplays: () => [primary, ...others] }
}

function overlaps(a: Rectangle, b: Rectangle): boolean {
  return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height
}

describe('background window', () => {
  it('is requested only by APA_BACKGROUND_WINDOW=1', () => {
    expect(backgroundWindowRequested({ APA_BACKGROUND_WINDOW: '1' })).toBe(true)
    expect(backgroundWindowRequested({})).toBe(false)
    expect(backgroundWindowRequested({ APA_BACKGROUND_WINDOW: '' })).toBe(false)
    expect(backgroundWindowRequested({ APA_BACKGROUND_WINDOW: '0' })).toBe(false)
    expect(backgroundWindowRequested({ APA_BACKGROUND_WINDOW: 'true' })).toBe(false)
  })

  it('clears a primary display that does not start at the origin', () => {
    const shifted = display({ x: 1000, y: 0, width: 1920, height: 1080 })
    expect(parkedX([shifted.bounds], 1920) + 1920).toBeLessThan(0)
  })

  it('re-parks the window whenever it leaves the maximized state', () => {
    const screen = screenOf(PRIMARY, LEFT)
    const moves: [number, number][] = []
    const fake = Object.assign(new EventEmitter(), {
      isDestroyed: () => false,
      getSize: () => [1400, 900],
      setPosition: (x: number, y: number) => {
        moves.push([x, y])
      }
    })
    keepParked(fake as unknown as BrowserWindow, screen)

    fake.emit('unmaximize')

    const { x, y } = parkedPosition(screen, 1400)
    expect(moves).toEqual([[x, y]])
    expect(overlaps({ x, y, width: 1400, height: 900 }, LEFT.bounds)).toBe(false)
  })

  it('leaves a destroyed window alone', () => {
    const moves: unknown[] = []
    const fake = Object.assign(new EventEmitter(), {
      isDestroyed: () => true,
      getSize: () => [1400, 900],
      setPosition: () => moves.push(1)
    })
    keepParked(fake as unknown as BrowserWindow, screenOf(PRIMARY))
    fake.emit('unmaximize')
    expect(moves).toEqual([])
  })
})
