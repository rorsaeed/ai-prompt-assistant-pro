import type { BrowserWindow, NativeTheme } from 'electron'
import type { AppConfig, DesignStyle } from '@shared/config'
import { stitchModePalette, stitchPaletteFor } from '@shared/stitch-palettes'

/**
 * The colour the main window paints before the renderer has drawn anything,
 * and wherever a resize uncovers an area it has not repainted yet.
 *
 * It is the resolved `--surface-app` of the stored design, mode and theme, so
 * the window never flashes a foreign colour on launch (themes.md §6, "Main-process
 * seeds"). The renderer's resolver lives in the renderer bundle, which MAIN does
 * not import; `window-background.test.ts` proves this table equals
 * `resolveDesignTokens(…).colors['surface-app']` for every design, mode and theme.
 *
 * The Stitch skin paints each palette's own Mica base, which lives in
 * shared data both halves read.
 */

type Mode = 'light' | 'dark'

const SURFACE_APP: Readonly<Record<DesignStyle, Readonly<Record<Mode, string>>>> = {
  signal: { dark: '#0b0c10', light: '#eeede8' },
  workbench: { dark: '#0c0d10', light: '#f4f4f1' }
}

/** Black, the AMOLED surface ladder's base, in both designs. */
const AMOLED_SURFACE_APP = '#000000'

/** The theme ids whose dark mode uses the AMOLED surfaces (themes.md §1). */
const AMOLED_THEMES: readonly string[] = ['amoled', 'high_contrast_light']

/**
 * `theme_mode` (`system` | `light` | `dark`) resolved to a mode exactly as
 * ThemeProvider resolves it: an unrecognised value is light, not the system's.
 */
export function colorModeOf(themeMode: string, systemPrefersDark: boolean): Mode {
  if (themeMode === 'dark') return 'dark'
  if (themeMode === 'system' && systemPrefersDark) return 'dark'
  return 'light'
}

export function windowBackgroundFor(
  config: Pick<AppConfig, 'design_style' | 'theme_mode' | 'theme_name'>,
  systemPrefersDark: boolean
): string {
  const mode = colorModeOf(config.theme_mode, systemPrefersDark)
  if (mode === 'dark' && AMOLED_THEMES.includes(config.theme_name)) return AMOLED_SURFACE_APP
  if (config.design_style === 'stitch') {
    return stitchModePalette(stitchPaletteFor(config.theme_name), mode).micaBase
  }
  return SURFACE_APP[config.design_style][mode]
}

/** Re-points an existing window's background after the design, mode or theme changed. */
export function syncWindowBackground(
  window: BrowserWindow,
  config: Pick<AppConfig, 'design_style' | 'theme_mode' | 'theme_name'>,
  systemPrefersDark: boolean
): void {
  if (window.isDestroyed()) return
  window.setBackgroundColor(windowBackgroundFor(config, systemPrefersDark))
}

type WindowConfig = Pick<AppConfig, 'design_style' | 'theme_mode' | 'theme_name'>

/**
 * Keeps `window`'s background on the resolved app surface when the OS switches
 * between light and dark, which under `theme_mode: system` changes the mode
 * without any config patch. Unsubscribes when the window closes.
 */
export function followSystemColorScheme(
  window: BrowserWindow,
  readConfig: () => WindowConfig,
  system: Pick<NativeTheme, 'on' | 'off' | 'shouldUseDarkColors'>
): void {
  const onUpdated = (): void => {
    syncWindowBackground(window, readConfig(), system.shouldUseDarkColors)
  }
  system.on('updated', onUpdated)
  window.once('closed', () => {
    system.off('updated', onUpdated)
  })
}
