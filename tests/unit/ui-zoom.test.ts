import { EventEmitter } from 'node:events'
import type { BrowserWindow } from 'electron'
import { describe, expect, it, vi } from 'vitest'
import {
  UI_ZOOM_DEFAULT,
  UI_ZOOM_MAX,
  UI_ZOOM_MIN,
  UI_ZOOM_PRESETS,
  UI_ZOOM_STEP,
  clampUiZoom,
  stepUiZoom,
  uiZoomLabel
} from '@shared/ui-zoom'
import {
  BASE_MIN_HEIGHT,
  BASE_MIN_WIDTH,
  attachUiZoom,
  matchUiZoomKey,
  minimumSizeAt,
  syncUiZoom,
  uiZoomAfter
} from '../../src/main/ui-zoom'

/**
 * The interface size: the arithmetic both halves share, and the MAIN half that
 * turns the stored value into the window's zoom and hears Ctrl + wheel and the chords.
 */

describe('the interface size values', () => {
  it('offers five presets inside the limits, the default among them', () => {
    expect(UI_ZOOM_PRESETS).toEqual([90, 100, 110, 125, 150])
    expect(UI_ZOOM_PRESETS).toContain(UI_ZOOM_DEFAULT)
    for (const preset of UI_ZOOM_PRESETS) {
      expect(preset).toBeGreaterThanOrEqual(UI_ZOOM_MIN)
      expect(preset).toBeLessThanOrEqual(UI_ZOOM_MAX)
    }
    expect([UI_ZOOM_MIN, UI_ZOOM_DEFAULT, UI_ZOOM_MAX, UI_ZOOM_STEP]).toEqual([80, 100, 200, 10])
  })

  it('clamps to a whole percentage inside the limits', () => {
    expect(clampUiZoom(100)).toBe(100)
    expect(clampUiZoom(112.4)).toBe(112)
    expect(clampUiZoom(10)).toBe(UI_ZOOM_MIN)
    expect(clampUiZoom(900)).toBe(UI_ZOOM_MAX)
    expect(clampUiZoom(Number.NaN)).toBe(UI_ZOOM_DEFAULT)
    expect(clampUiZoom(Number.POSITIVE_INFINITY)).toBe(UI_ZOOM_DEFAULT)
  })

  it('steps to the next multiple of ten, from a multiple or from between two', () => {
    expect(stepUiZoom(100, 'in')).toBe(110)
    expect(stepUiZoom(100, 'out')).toBe(90)
    // 125 is a preset that is not a multiple of the step.
    expect(stepUiZoom(125, 'in')).toBe(130)
    expect(stepUiZoom(125, 'out')).toBe(120)
  })

  it('stops at the limits', () => {
    expect(stepUiZoom(UI_ZOOM_MAX, 'in')).toBe(UI_ZOOM_MAX)
    expect(stepUiZoom(UI_ZOOM_MIN, 'out')).toBe(UI_ZOOM_MIN)
    expect(stepUiZoom(195, 'in')).toBe(UI_ZOOM_MAX)
    expect(stepUiZoom(85, 'out')).toBe(UI_ZOOM_MIN)
  })

  it('walks every step from the floor to the ceiling and back', () => {
    const up: number[] = []
    for (let size = UI_ZOOM_MIN; size < UI_ZOOM_MAX; size = stepUiZoom(size, 'in')) up.push(size)
    expect(up).toEqual([80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190])
    let size = UI_ZOOM_MAX
    for (let i = 0; i < up.length; i++) size = stepUiZoom(size, 'out')
    expect(size).toBe(UI_ZOOM_MIN)
  })

  it('writes a size as a percentage', () => {
    expect(uiZoomLabel(125)).toBe('125%')
  })
})

const key = (
  input: Partial<Parameters<typeof matchUiZoomKey>[0]>
): Parameters<typeof matchUiZoomKey>[0] => ({
  type: 'keyDown',
  control: true,
  alt: false,
  meta: false,
  key: '',
  code: '',
  ...input
})

describe('the zoom chords', () => {
  it('matches plus, equals, minus and zero with Ctrl, on the main block and the number pad', () => {
    expect(matchUiZoomKey(key({ key: '=', code: 'Equal' }))).toBe('in')
    expect(matchUiZoomKey(key({ key: '+', code: 'Equal' }))).toBe('in')
    expect(matchUiZoomKey(key({ key: '+', code: 'NumpadAdd' }))).toBe('in')
    expect(matchUiZoomKey(key({ key: '-', code: 'Minus' }))).toBe('out')
    expect(matchUiZoomKey(key({ key: '-', code: 'NumpadSubtract' }))).toBe('out')
    expect(matchUiZoomKey(key({ key: '0', code: 'Digit0' }))).toBe('reset')
    expect(matchUiZoomKey(key({ key: '0', code: 'Numpad0' }))).toBe('reset')
  })

  it('follows the character on a layout that moves it, and the digit key under any layout', () => {
    // German: plus is its own key (BracketRight) and minus sits where Slash is.
    expect(matchUiZoomKey(key({ key: '+', code: 'BracketRight' }))).toBe('in')
    expect(matchUiZoomKey(key({ key: '-', code: 'Slash' }))).toBe('out')
    // A layout whose zero key types another character with Ctrl held.
    expect(matchUiZoomKey(key({ key: '٠', code: 'Digit0' }))).toBe('reset')
  })

  it('leaves every other key and every other modifier state to the page', () => {
    expect(matchUiZoomKey(key({ key: '1', code: 'Digit1' }))).toBeNull()
    expect(matchUiZoomKey(key({ key: 'k', code: 'KeyK' }))).toBeNull()
    expect(matchUiZoomKey(key({ key: '/', code: 'Slash' }))).toBeNull()
    // No Ctrl: the character is being typed.
    expect(matchUiZoomKey(key({ key: '=', code: 'Equal', control: false }))).toBeNull()
    // AltGr arrives as Ctrl + Alt and types a character on many layouts.
    expect(matchUiZoomKey(key({ key: '0', code: 'Digit0', alt: true }))).toBeNull()
    expect(matchUiZoomKey(key({ key: '=', code: 'Equal', meta: true }))).toBeNull()
    // The release of a chord is not a second press.
    expect(matchUiZoomKey(key({ key: '=', code: 'Equal', type: 'keyUp' }))).toBeNull()
  })

  it('turns a command into the next size', () => {
    expect(uiZoomAfter(110, 'in')).toBe(120)
    expect(uiZoomAfter(110, 'out')).toBe(100)
    expect(uiZoomAfter(170, 'reset')).toBe(UI_ZOOM_DEFAULT)
  })
})

describe('the minimum window size', () => {
  const roomy = { width: 2560, height: 1400 }

  it('keeps 800 x 600 CSS pixels of room at every size', () => {
    expect(minimumSizeAt(100, roomy)).toEqual({ width: BASE_MIN_WIDTH, height: BASE_MIN_HEIGHT })
    expect(minimumSizeAt(150, roomy)).toEqual({ width: 1200, height: 900 })
    expect(minimumSizeAt(200, roomy)).toEqual({ width: 1600, height: 1200 })
    expect(minimumSizeAt(80, roomy)).toEqual({ width: 640, height: 480 })
  })

  it('never asks for more than the display has', () => {
    expect(minimumSizeAt(200, { width: 1366, height: 728 })).toEqual({ width: 1366, height: 728 })
    expect(minimumSizeAt(150, { width: 1920, height: 728 })).toEqual({ width: 1200, height: 728 })
  })
})

interface FakeWindow {
  window: BrowserWindow
  contents: EventEmitter & { setZoomFactor: ReturnType<typeof vi.fn> }
  setMinimumSize: ReturnType<typeof vi.fn>
  setSize: ReturnType<typeof vi.fn>
  state: { destroyed: boolean; maximized: boolean; size: [number, number] }
}

function fakeWindow(size: [number, number] = [1400, 900]): FakeWindow {
  const state = { destroyed: false, maximized: false, size }
  const contents = Object.assign(new EventEmitter(), { setZoomFactor: vi.fn() })
  const setMinimumSize = vi.fn()
  const setSize = vi.fn((width: number, height: number) => {
    state.size = [width, height]
  })
  const window = {
    webContents: contents,
    isDestroyed: () => state.destroyed,
    isMaximized: () => state.maximized,
    isFullScreen: () => false,
    getBounds: () => ({ x: 0, y: 0, width: state.size[0], height: state.size[1] }),
    getSize: () => state.size,
    setMinimumSize,
    setSize
  } as unknown as BrowserWindow
  return { window, contents, setMinimumSize, setSize, state }
}

const screen = {
  getDisplayMatching: () => ({ workAreaSize: { width: 2560, height: 1400 } })
} as unknown as Parameters<typeof syncUiZoom>[2]

/** A window bound to a value the test holds, as `index.ts` binds it to the config. */
function attached(start: number, size?: [number, number]) {
  const fake = fakeWindow(size)
  const stored = { value: start }
  const write = vi.fn((percent: number) => {
    stored.value = percent
    syncUiZoom(fake.window, percent, screen)
  })
  attachUiZoom(fake.window, { read: () => stored.value, write, screen })
  return { ...fake, stored, write }
}

const pressed = (contents: EventEmitter, input: Partial<Parameters<typeof matchUiZoomKey>[0]>) => {
  const event = { preventDefault: vi.fn() }
  contents.emit('before-input-event', event, key(input))
  return event.preventDefault
}

describe('a window that follows the interface size', () => {
  it('wears the stored size at once, and again after every load', () => {
    const { contents, setMinimumSize } = attached(125)
    expect(contents.setZoomFactor).toHaveBeenLastCalledWith(1.25)
    expect(setMinimumSize).toHaveBeenLastCalledWith(1000, 750)

    contents.setZoomFactor.mockClear()
    contents.emit('did-finish-load')
    expect(contents.setZoomFactor).toHaveBeenCalledExactlyOnceWith(1.25)
  })

  it('wears it again on every tab switch, each of which is a URL Chromium has no zoom for', () => {
    const { contents, stored } = attached(125)
    contents.setZoomFactor.mockClear()
    contents.emit('did-navigate-in-page', {}, 'file:///app/index.html#/chat')
    expect(contents.setZoomFactor).toHaveBeenCalledExactlyOnceWith(1.25)

    // The size in force at the time of the switch, not the one the window opened with.
    stored.value = 150
    contents.emit('did-navigate-in-page', {}, 'file:///app/index.html#/image-studio')
    expect(contents.setZoomFactor).toHaveBeenLastCalledWith(1.5)
  })

  it('stores a step for each notch of an unclaimed Ctrl + wheel', () => {
    const { contents, stored, write } = attached(100)
    contents.emit('zoom-changed', {}, 'in')
    expect(stored.value).toBe(110)
    expect(contents.setZoomFactor).toHaveBeenLastCalledWith(1.1)
    contents.emit('zoom-changed', {}, 'out')
    contents.emit('zoom-changed', {}, 'out')
    expect(stored.value).toBe(90)
    expect(write).toHaveBeenCalledTimes(3)
  })

  it('takes the three chords and keeps them from the page and the default menu', () => {
    const { contents, stored } = attached(100)
    expect(pressed(contents, { key: '=', code: 'Equal' })).toHaveBeenCalledOnce()
    expect(stored.value).toBe(110)
    expect(pressed(contents, { key: '-', code: 'Minus' })).toHaveBeenCalledOnce()
    expect(pressed(contents, { key: '-', code: 'Minus' })).toHaveBeenCalledOnce()
    expect(stored.value).toBe(90)
    expect(pressed(contents, { key: '0', code: 'Digit0' })).toHaveBeenCalledOnce()
    expect(stored.value).toBe(UI_ZOOM_DEFAULT)
  })

  it('lets any other key through untouched', () => {
    const { contents, stored, write } = attached(100)
    expect(pressed(contents, { key: '1', code: 'Digit1' })).not.toHaveBeenCalled()
    expect(pressed(contents, { key: '=', code: 'Equal', control: false })).not.toHaveBeenCalled()
    expect(stored.value).toBe(100)
    expect(write).not.toHaveBeenCalled()
  })

  it('writes nothing at a limit, but still keeps the chord', () => {
    const top = attached(UI_ZOOM_MAX)
    expect(pressed(top.contents, { key: '=', code: 'Equal' })).toHaveBeenCalledOnce()
    top.contents.emit('zoom-changed', {}, 'in')
    expect(top.write).not.toHaveBeenCalled()

    const reset = attached(UI_ZOOM_DEFAULT)
    pressed(reset.contents, { key: '0', code: 'Digit0' })
    expect(reset.write).not.toHaveBeenCalled()
  })

  it('grows a window that a larger size leaves under the new minimum', () => {
    const { contents, setSize, state } = attached(100, [900, 650])
    expect(setSize).not.toHaveBeenCalled()
    contents.emit('zoom-changed', {}, 'in')
    contents.emit('zoom-changed', {}, 'in')
    // 120%: the minimum is 960 x 720.
    expect(state.size).toEqual([960, 720])
  })

  it('leaves a maximized window its size', () => {
    const fake = fakeWindow([900, 650])
    fake.state.maximized = true
    attachUiZoom(fake.window, { read: () => 150, write: vi.fn(), screen })
    expect(fake.setMinimumSize).toHaveBeenLastCalledWith(1200, 900)
    expect(fake.setSize).not.toHaveBeenCalled()
  })

  it('reads an unusable stored value as the default', () => {
    const { contents } = attached(Number.NaN)
    expect(contents.setZoomFactor).toHaveBeenLastCalledWith(1)
  })

  it('does not touch a window that was never attached, or one that is gone', () => {
    const stranger = fakeWindow()
    syncUiZoom(stranger.window, 150, screen)
    expect(stranger.contents.setZoomFactor).not.toHaveBeenCalled()

    const closed = attached(100)
    closed.contents.setZoomFactor.mockClear()
    closed.state.destroyed = true
    syncUiZoom(closed.window, 150, screen)
    expect(closed.contents.setZoomFactor).not.toHaveBeenCalled()
  })
})
