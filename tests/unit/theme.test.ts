import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_THEME_NAME, DESIGN_STYLES } from '@shared/config'
import {
  assertThemeComplete,
  resolveActiveTheme,
  themeProperties,
  type ActiveTheme
} from '../../src/renderer/src/theme/active-theme'
import {
  COLOR_TOKEN_NAMES,
  DESIGN_THEME_IDS,
  DESIGN_THEME_LABELS,
  FALLBACK_DESIGN_THEME,
  designThemeIdOf,
  resolveDesignTokens,
  tokenVar,
  type ColorMode
} from '../../src/renderer/src/theme/design-tokens'
import { contrastRatio, isPaintableColor } from '../../src/renderer/src/theme/srgb'

/**
 * The themes the app paints with: eleven theme ids, each
 * resolved in both designs and both modes into the token contract. The
 * automated validation of the Phase 1 plan still runs here, against what the
 * app applies:
 *  - **token completeness** — every theme defines every contract token; a
 *    missing token must fail, not fall back;
 *  - **contrast validation** — the text pairs stay readable.
 * The legacy `--c-*` bridge is gone, and nothing may name it again.
 */

/** The ten `theme_name` values every installation before the redesign could hold, in their old picker order. */
const PRE_REDESIGN_THEMES = [
  'stitch',
  'ocean',
  'forest',
  'sunset',
  'rose',
  'slate',
  'corporate',
  'high_contrast_light',
  'amoled',
  'winui3'
] as const

/** The names the old theme picker showed for them; the menu keeps every one. */
const PRE_REDESIGN_LABELS: Readonly<Record<(typeof PRE_REDESIGN_THEMES)[number], string>> = {
  stitch: 'Stitch Purple',
  ocean: 'Ocean Blue',
  forest: 'Forest Green',
  sunset: 'Sunset Orange',
  rose: 'Rose Pink',
  slate: 'Slate Gray',
  corporate: 'Corporate Blue',
  high_contrast_light: 'High Contrast',
  amoled: 'AMOLED Black',
  winui3: 'Windows 11'
}

const MODES: readonly ColorMode[] = ['light', 'dark']

const EVERY_COMBINATION = DESIGN_STYLES.flatMap((design) =>
  MODES.flatMap((mode) => DESIGN_THEME_IDS.map((theme) => `${design}:${mode}:${theme}`))
)

function themeOf(key: string): ActiveTheme {
  const [design, mode, theme] = key.split(':')
  if (design !== 'signal' && design !== 'workbench') throw new Error(key)
  if (mode !== 'light' && mode !== 'dark') throw new Error(key)
  return resolveActiveTheme(design, mode, theme ?? '')
}

describe('theme registry', () => {
  it('has eleven theme ids: signature first, then the ten the app always had', () => {
    expect(DESIGN_THEME_IDS).toHaveLength(11)
    expect(DESIGN_THEME_IDS[0]).toBe('signature')
    expect(DESIGN_THEME_IDS.slice(1)).toEqual([...PRE_REDESIGN_THEMES])
  })

  it('names signature "Signature" and keeps every other theme name', () => {
    expect(DESIGN_THEME_LABELS.signature).toBe('Signature')
    for (const id of PRE_REDESIGN_THEMES) {
      expect(DESIGN_THEME_LABELS[id]).toBe(PRE_REDESIGN_LABELS[id])
    }
  })

  it('falls back to signature, the new-install default, for an unknown id', () => {
    expect(FALLBACK_DESIGN_THEME).toBe('signature')
    expect(DEFAULT_THEME_NAME).toBe(FALLBACK_DESIGN_THEME)
    expect(designThemeIdOf('nope')).toBe('signature')
    expect(designThemeIdOf('winui3')).toBe('winui3')
    for (const design of DESIGN_STYLES) {
      for (const mode of MODES) {
        const unknown = resolveActiveTheme(design, mode, 'nope')
        expect(unknown.themeId).toBe('signature')
        expect(unknown.colors).toEqual(resolveActiveTheme(design, mode, 'signature').colors)
      }
    }
  })
})

describe('token completeness', () => {
  it.each(EVERY_COMBINATION)('applies every contract token, and only those, for %s', (key) => {
    const theme = themeOf(key)
    expect(() => assertThemeComplete(theme)).not.toThrow()
    const properties = themeProperties(theme)
    const names = properties.map(([name]) => name)
    expect(names).toHaveLength(COLOR_TOKEN_NAMES.length)
    expect(new Set(names).size).toBe(names.length)
    expect(names).toEqual(COLOR_TOKEN_NAMES.map((name) => tokenVar(name)))
    expect(names.filter((name) => name.startsWith('--c-'))).toEqual([])
    for (const [, value] of properties) expect(isPaintableColor(value)).toBe(true)
  })

  it('fails loudly on a missing or unresolved token instead of falling back', () => {
    const theme = resolveActiveTheme('signal', 'dark', 'signature')
    const missing: ActiveTheme = { ...theme, colors: { ...theme.colors, 'accent-text': '' } }
    expect(() => assertThemeComplete(missing)).toThrow(/--accent-text/)
    const unresolved: ActiveTheme = {
      ...theme,
      colors: { ...theme.colors, accent: 'oklch(0.8 0.2 128)' }
    }
    expect(() => assertThemeComplete(unresolved)).toThrow(/--accent/)
  })
})

describe('no legacy colour name survives', () => {
  it('names no --c-* custom property anywhere in the renderer or the Tailwind config', () => {
    const used: string[] = []
    const scan = (path: string): void => {
      if (statSync(path).isDirectory()) {
        for (const entry of readdirSync(path)) scan(join(path, entry))
        return
      }
      if (!/\.(tsx?|css|js|html)$/.test(path)) return
      for (const match of readFileSync(path, 'utf8').matchAll(/--c-[a-z][a-z-]*[a-z]/g)) {
        used.push(`${path}: ${match[0]}`)
      }
    }
    scan(join('src', 'renderer'))
    scan('tailwind.config.js')
    expect(used).toEqual([])
  })
})

describe('contrast validation', () => {
  it.each(EVERY_COMBINATION)('keeps the text pairs readable for %s', (key) => {
    const { colors } = themeOf(key)
    const surface = colors.surface
    expect(contrastRatio(colors.fg, surface)).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(colors['fg-muted'], surface)).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(colors['accent-text'], surface)).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(colors['danger-text'], surface)).toBeGreaterThanOrEqual(4.5)
    // Inverse text on a text-strength accent or danger colour stays readable.
    expect(contrastRatio(colors['fg-inverse'], colors['accent-text'])).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(colors['fg-inverse'], colors['danger-text'])).toBeGreaterThanOrEqual(4.5)
  })

  it('reaches AAA on the high-contrast theme, which is the point of it', () => {
    for (const design of DESIGN_STYLES) {
      for (const mode of MODES) {
        const { colors } = resolveActiveTheme(design, mode, 'high_contrast_light')
        expect(contrastRatio(colors.fg, colors.surface)).toBeGreaterThan(7)
      }
    }
  })
})

describe('each theme looks like itself in both designs', () => {
  const ACCENT_FAMILIES = DESIGN_THEME_IDS.filter(
    (id) => id !== 'amoled' && id !== 'high_contrast_light'
  )

  it.each(DESIGN_STYLES.flatMap((design) => MODES.map((mode) => `${design}:${mode}`)))(
    'gives the nine accent families nine different accents in %s',
    (key) => {
      const [design, mode] = key.split(':') as [(typeof DESIGN_STYLES)[number], ColorMode]
      const accents = ACCENT_FAMILIES.map(
        (id) => resolveDesignTokens(design, mode, id).colors.accent
      )
      expect(new Set(accents).size).toBe(ACCENT_FAMILIES.length)
    }
  )

  it('paints AMOLED black surfaces in dark mode only', () => {
    for (const design of DESIGN_STYLES) {
      expect(resolveActiveTheme(design, 'dark', 'amoled').colors['surface-app']).toBe('#000000')
      expect(resolveActiveTheme(design, 'light', 'amoled').colors).toEqual(
        resolveActiveTheme(design, 'light', 'stitch').colors
      )
    }
  })

  it('changes the accent when the design changes, in every theme and mode', () => {
    for (const mode of MODES) {
      for (const theme of DESIGN_THEME_IDS) {
        expect(resolveActiveTheme('signal', mode, theme).colors.accent).not.toBe(
          resolveActiveTheme('workbench', mode, theme).colors.accent
        )
      }
    }
  })
})

describe('first-paint seeds (index.css)', () => {
  const css = readFileSync(join('src', 'renderer', 'src', 'index.css'), 'utf8').replace(/\r\n/g, '\n')

  /** The declarations of the seed block whose selector list ends with `selector`. */
  function seedBlock(selector: string, light: boolean): Map<string, string> {
    const blocks = [...css.matchAll(/([^{}]*)\{([^{}]*)\}/g)]
    const found = blocks.filter(([, head]) => {
      const lines = (head ?? '').trim().split('\n')
      return lines[lines.length - 1]?.trim() === selector
    })
    const index = light ? 1 : 0
    const body = found[index]?.[2]
    if (body === undefined) throw new Error(`No ${light ? 'light' : 'dark'} seed block for ${selector}`)
    return new Map(
      [...body.matchAll(/(--[a-z-]+):\s*([^;]+);/g)].map(([, name, value]) => [name!, value!.trim()])
    )
  }

  it.each(DESIGN_STYLES.flatMap((design) => MODES.map((mode) => `${design}:${mode}`)))(
    'seeds %s with the values the resolver paints for a default installation',
    (key) => {
      const [design, mode] = key.split(':') as [(typeof DESIGN_STYLES)[number], ColorMode]
      const seeds = seedBlock(`:root[data-design='${design}']`, mode === 'light')
      const theme = resolveActiveTheme(design, mode, DEFAULT_THEME_NAME)
      expect(seeds.size).toBeGreaterThan(0)
      for (const [name, value] of seeds) {
        expect(name.startsWith('--c-'), name).toBe(false)
        const expected = theme.colors[name.slice(2) as keyof typeof theme.colors]
        expect(expected, name).toBeDefined()
        expect(value, name).toBe(expected)
      }
    }
  )
})
