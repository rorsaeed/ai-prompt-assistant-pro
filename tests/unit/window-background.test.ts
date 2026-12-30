import { EventEmitter } from 'node:events'
import type { BrowserWindow, NativeTheme } from 'electron'
import { describe, expect, it, vi } from 'vitest'
import { CUSTOM_THEME_NAME, DESIGN_CHOICES } from '@shared/config'
import {
  colorModeOf,
  followSystemColorScheme,
  syncWindowBackground,
  windowBackgroundFor
} from '../../src/main/window-background'
import { DESIGN_THEME_IDS, resolveDesignTokens } from '../../src/renderer/src/theme/design-tokens'

/**
 * MAIN paints the window with the stored design's app surface
 * before the renderer draws, so launch never flashes a foreign colour. MAIN
 * cannot import the renderer's resolver; this proves its table agrees with it.
 */

describe('window background', () => {
  it('resolves theme_mode the way ThemeProvider does', () => {
    expect(colorModeOf('dark', false)).toBe('dark')
    expect(colorModeOf('light', true)).toBe('light')
    expect(colorModeOf('system', true)).toBe('dark')
    expect(colorModeOf('system', false)).toBe('light')
    expect(colorModeOf('unexpected', true)).toBe('light')
    expect(colorModeOf('unexpected', false)).toBe('light')
  })

  it('is the resolved --surface-app for every design, skin, mode and theme', () => {
    for (const design_style of DESIGN_CHOICES) {
      for (const theme_mode of ['light', 'dark'] as const) {
        for (const theme_name of [...DESIGN_THEME_IDS, 'unknown-theme']) {
          const expected = resolveDesignTokens(design_style, theme_mode, theme_name).colors[
            'surface-app'
          ]
          expect(
            windowBackgroundFor({ design_style, theme_mode, theme_name }, false),
            `${design_style}/${theme_mode}/${theme_name}`
          ).toBe(expected)
        }
      }
    }
  })

  it('paints the custom theme in the surface it stands on, whatever its colour', () => {
    // MAIN reads no `custom_accent_color`: the app surface does not depend on the accent.
    for (const design_style of DESIGN_CHOICES) {
      for (const theme_mode of ['light', 'dark'] as const) {
        for (const pick of ['#d6336c', '#ffffff', '#000000']) {
          const expected = resolveDesignTokens(design_style, theme_mode, CUSTOM_THEME_NAME, pick).colors[
            'surface-app'
          ]
          expect(
            windowBackgroundFor({ design_style, theme_mode, theme_name: CUSTOM_THEME_NAME }, false),
            `${design_style}/${theme_mode}/${pick}`
          ).toBe(expected)
        }
      }
    }
  })

  it('follows the system preference when the mode is system', () => {
    const config = { design_style: 'workbench' as const, theme_mode: 'system', theme_name: 'signature' }
    expect(windowBackgroundFor(config, true)).toBe('#0c0d10')
    expect(windowBackgroundFor(config, false)).toBe('#f4f4f1')
  })

  it('re-points a live window, and leaves a destroyed one alone', () => {
    const live = { isDestroyed: () => false, setBackgroundColor: vi.fn() }
    syncWindowBackground(
      live as unknown as BrowserWindow,
      { design_style: 'signal', theme_mode: 'dark', theme_name: 'amoled' },
      false
    )
    expect(live.setBackgroundColor).toHaveBeenCalledWith('#000000')

    const gone = { isDestroyed: () => true, setBackgroundColor: vi.fn() }
    syncWindowBackground(
      gone as unknown as BrowserWindow,
      { design_style: 'signal', theme_mode: 'dark', theme_name: 'signature' },
      false
    )
    expect(gone.setBackgroundColor).not.toHaveBeenCalled()
  })

  it('re-points the window when the OS scheme changes under theme_mode system', () => {
    const system = Object.assign(new EventEmitter(), { shouldUseDarkColors: true })
    const windowEvents = new EventEmitter()
    const window = Object.assign(windowEvents, {
      isDestroyed: () => false,
      setBackgroundColor: vi.fn()
    })
    let config = { design_style: 'signal' as const, theme_mode: 'system', theme_name: 'signature' }
    followSystemColorScheme(
      window as unknown as BrowserWindow,
      () => config,
      system as unknown as NativeTheme
    )

    system.shouldUseDarkColors = false
    system.emit('updated')
    expect(window.setBackgroundColor).toHaveBeenLastCalledWith('#eeede8')

    system.shouldUseDarkColors = true
    system.emit('updated')
    expect(window.setBackgroundColor).toHaveBeenLastCalledWith('#0b0c10')

    // An explicit mode ignores the OS; the stored config is read each time.
    config = { ...config, theme_mode: 'light' }
    system.emit('updated')
    expect(window.setBackgroundColor).toHaveBeenLastCalledWith('#eeede8')

    // Closing the window drops the subscription.
    windowEvents.emit('closed')
    expect(system.listenerCount('updated')).toBe(0)
  })
})
