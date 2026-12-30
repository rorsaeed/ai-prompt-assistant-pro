import { useEffect, useInsertionEffect, useMemo, useState, type ReactNode } from 'react'
import { DEFAULT_THEME_NAME, type DesignChoice } from '@shared/config'
import { useConfigStore } from '../stores/config'
import { applyTheme, resolveActiveTheme, type ActiveTheme } from './active-theme'
import { useDesignChoice } from './design'
import type { ColorMode } from './design-tokens'

/**
 * Applies the active design, mode and theme to `<html>`.
 *
 * `theme_mode` is `system` | `light` | `dark`; `system`
 * follows `prefers-color-scheme`, which is what Flutter's `ThemeMode.system`
 * resolves to on desktop. `design_style` and `theme_name` then pick the
 * colours through the token resolver (`design-tokens.ts`).
 *
 * Every colour token is set inline on `<html>`
 * as a concrete sRGB string, alongside `data-design`, `data-skin`, `data-theme`
 * and `color-scheme`. All of it happens in one insertion effect, before the browser
 * paints, so a design or theme switch never shows a frame with the new static
 * tokens and the old colours, and nothing below the provider remounts. An
 * insertion effect rather than a layout effect: React runs a
 * child's layout effects before its parent's, and the components that measure
 * themselves there (every auto-growing text area) must see the new design's
 * type on `<html>`, not the old one's.
 * `index.html` ships the default `data-design` so the attribute exists before
 * React runs, and `index.css` seeds that design's first-paint colours.
 */

function usePrefersDark(): boolean {
  const query = useMemo(
    () =>
      typeof window !== 'undefined' && typeof window.matchMedia === 'function'
        ? window.matchMedia('(prefers-color-scheme: dark)')
        : null,
    []
  )
  const [dark, setDark] = useState(query?.matches ?? true)

  useEffect(() => {
    if (query === null) return undefined
    const handler = (event: MediaQueryListEvent): void => setDark(event.matches)
    query.addEventListener('change', handler)
    return () => query.removeEventListener('change', handler)
  }, [query])

  return dark
}

export interface ResolvedTheme extends ActiveTheme {
  readonly isDark: boolean
}

/**
 * The colours the page is painted with, for JavaScript that paints itself:
 * the Home canvas, the sandboxed SVG preview, the storyboard waveform and
 * sheet, the theme menu's swatches. Re-resolves whenever the design, the mode
 * or the theme changes.
 */
export function useResolvedColors(): ResolvedTheme {
  const config = useConfigStore((s) => s.config)
  const prefersDark = usePrefersDark()
  // The choice, not the structural design: a skin brings its own colours.
  const design: DesignChoice = useDesignChoice()
  const themeMode = config?.theme_mode ?? 'system'
  const isDark = themeMode === 'dark' || (themeMode === 'system' && prefersDark)
  const mode: ColorMode = isDark ? 'dark' : 'light'
  const themeName = config?.theme_name ?? DEFAULT_THEME_NAME
  // The custom theme's colour; the resolver ignores it for every preset.
  const customAccent = config?.custom_accent_color ?? ''
  return useMemo(
    () => ({ ...resolveActiveTheme(design, mode, themeName, customAccent), isDark }),
    [design, mode, themeName, customAccent, isDark]
  )
}

export function ThemeProvider({ children }: { children: ReactNode }): React.JSX.Element {
  const theme = useResolvedColors()
  const configLoaded = useConfigStore((s) => s.config !== null)

  useInsertionEffect(() => {
    // Until the stored config arrives the design and mode are unknown, and the
    // defaults would paint a colour the user may not have picked. MAIN already
    // painted the window with the stored ones, so leave the page alone.
    if (!configLoaded) return
    applyTheme(document.documentElement, theme)
  }, [theme, configLoaded])

  return <>{children}</>
}
